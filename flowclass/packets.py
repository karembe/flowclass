"""Count the packets of a capture and find their time range by reading its headers, without NFStream.

This is an independent check of the flow extraction: every packet is put in one category
from its own headers. The categories in FLOW_CATEGORIES are the ones NFStream puts in flows,
so their total must equal the packets found in the flows.
"""

import mmap
import struct
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

LINKTYPE_LINUX_SLL = 113
# A Linux cooked header is 16 bytes long and ends with the 2-byte protocol number
SLL_PROTOCOL_OFFSET = 14
SLL_HEADER_SIZE = 16

ETHERTYPE_IPV4 = 0x0800
ETHERTYPE_IPV6 = 0x86DD
ETHERTYPE_ARP = 0x0806
ETHERTYPE_VLAN = 0x8100

# IP protocol numbers that announce another IP packet inside
PROTO_IPV4_INSIDE = 4
PROTO_IPV6_INSIDE = 41

# IPv6 extension headers: hop-by-hop, routing, authentication, destination options, mobility
IPV6_EXTENSIONS = {0, 43, 51, 60, 135}
IPV6_AUTHENTICATION = 51
IPV6_FRAGMENT = 44

# "First" fragments hold the port numbers and are metered; "later" ones do not and are dropped
FLOW_CATEGORIES = ("ipv4", "ipv4_first_fragment", "ipv6", "ipv6_first_fragment")
OTHER_CATEGORIES = ("ipv4_later_fragment", "ipv6_later_fragment", "arp", "other_non_ip", "malformed")
CATEGORIES = FLOW_CATEGORIES + OTHER_CATEGORIES

# Classic pcap magic numbers (microseconds, nanoseconds), read with each byte order
PCAP_MAGICS = {
    struct.pack(order + "I", magic): order for order in "<>" for magic in (0xA1B2C3D4, 0xA1B23C4D)
}
PCAP_HEADER_SIZE = 24
PCAP_RECORD_HEADER_SIZE = 16

PCAPNG_MAGIC = b"\x0a\x0d\x0d\x0a"
PCAPNG_BYTE_ORDERS = {struct.pack(order + "I", 0x1A2B3C4D): order for order in "<>"}
PCAPNG_INTERFACE = 1
PCAPNG_SIMPLE_PACKET = 3
PCAPNG_ENHANCED_PACKET = 6
# Block type, block length and the length repeated at the end
PCAPNG_MIN_BLOCK_SIZE = 12
# Interface options: unit of the packet times, and seconds to add to them
PCAPNG_OPTION_END = 0
PCAPNG_OPTION_TIME_RESOLUTION = 9
PCAPNG_OPTION_TIME_OFFSET = 14

# Largest packet accepted by libpcap; a larger value means that the file is damaged
MAX_CAPTURED_LENGTH = 262_144

# The whole milliseconds around a packet time: (next one, previous one), equal if the time is whole
Milliseconds = tuple[int, int]

# One piece of a capture file: (end offset, frame offset, captured length, time in milliseconds).
# The frame offset is None for file headers and blocks that hold no packet.
# The time is None when there is no packet or the block stores no time.
Record = tuple[int, int | None, int, Milliseconds | None]


class CaptureError(ValueError):
    """The capture file is damaged or uses a format that this reader does not support."""


@dataclass(frozen=True)
class CaptureSummary:
    """Packets per category, where the last complete record ends, and the time range of the packets.

    The range is rounded inwards: first_ms up and last_ms down. It never includes a moment that the
    capture does not cover. It is empty (first_ms > last_ms) if no whole millisecond lies between the packets.
    """

    counts: dict[str, int]
    complete_size: int
    first_ms: int | None
    last_ms: int | None

    @property
    def total(self) -> int:
        """All complete packets of the capture."""
        return sum(self.counts.values())

    @property
    def expected_in_flows(self) -> int:
        """Packets that NFStream must put in flows, according to their headers."""
        return sum(self.counts[name] for name in FLOW_CATEGORIES)


def _check_link_type(link_type: int) -> None:
    """Refuse link types whose headers this reader cannot interpret."""
    if link_type != LINKTYPE_LINUX_SLL:
        raise CaptureError(f"unsupported link type {link_type}, expected {LINKTYPE_LINUX_SLL}")


def _check_captured_length(length: int, offset: int) -> None:
    """Refuse absurd packet lengths, a sign of a damaged file."""
    if length > MAX_CAPTURED_LENGTH:
        raise CaptureError(f"damaged packet length {length} at byte {offset}")


def _to_milliseconds(units: int, per_second: int) -> Milliseconds:
    """Convert a time to milliseconds, rounded up and rounded down, with exact integer arithmetic."""
    down, rest = divmod(units * 1000, per_second)
    return down + (rest > 0), down


def _classic_records(data, order: str) -> Iterator[Record]:
    """Read a classic pcap: one file header, then one small header before each packet."""
    size = len(data)
    if size < PCAP_HEADER_SIZE:
        return
    _check_link_type(struct.unpack_from(order + "I", data, 20)[0])
    # The second magic number announces nanoseconds instead of microseconds
    per_second = 1_000_000_000 if struct.unpack_from(order + "I", data)[0] == 0xA1B23C4D else 1_000_000
    yield PCAP_HEADER_SIZE, None, 0, None
    offset = PCAP_HEADER_SIZE
    # Seconds, fraction of a second, captured length, original length
    read_header = struct.Struct(order + "III4x").unpack_from
    while offset + PCAP_RECORD_HEADER_SIZE <= size:
        seconds, fraction, captured = read_header(data, offset)
        _check_captured_length(captured, offset)
        frame = offset + PCAP_RECORD_HEADER_SIZE
        offset = frame + captured
        if offset > size:
            return
        yield offset, frame, captured, _to_milliseconds(seconds * per_second + fraction, per_second)


def _interface_clock(data, start: int, end: int, order: str) -> tuple[int, int]:
    """Read the options of an interface: time units per second and offset in seconds."""
    per_second, offset_seconds = 1_000_000, 0
    while start + 4 <= end:
        code, length = struct.unpack_from(order + "HH", data, start)
        value = start + 4
        if code == PCAPNG_OPTION_END or value + length > end:
            break
        if code == PCAPNG_OPTION_TIME_RESOLUTION and length == 1:
            # The highest bit selects a power of 2 instead of a power of 10
            per_second = (2 if data[value] & 0x80 else 10) ** (data[value] & 0x7F)
        elif code == PCAPNG_OPTION_TIME_OFFSET and length == 8:
            offset_seconds = struct.unpack_from(order + "q", data, value)[0]
        # Each option is padded to a multiple of 4 bytes
        start = value + length + (-length % 4)
    return per_second, offset_seconds


def _pcapng_records(data) -> Iterator[Record]:
    """Read a pcapng: a list of blocks, each with its type and its length at both ends."""
    size = len(data)
    offset = 0
    order = "<"
    snap_lengths: list[int] = []
    clocks: list[tuple[int, int]] = []
    while offset + PCAPNG_MIN_BLOCK_SIZE <= size:
        is_section = data[offset : offset + 4] == PCAPNG_MAGIC
        if is_section:
            # Each section chooses its byte order and starts a new list of interfaces
            order = PCAPNG_BYTE_ORDERS.get(data[offset + 8 : offset + 12])
            if order is None:
                raise CaptureError(f"unknown pcapng byte order at byte {offset}")
            snap_lengths, clocks = [], []
        block_type, length = struct.unpack_from(order + "II", data, offset)
        if length < PCAPNG_MIN_BLOCK_SIZE or length % 4:
            raise CaptureError(f"damaged block length {length} at byte {offset}")
        end = offset + length
        if end > size:
            return
        if struct.unpack_from(order + "I", data, end - 4)[0] != length:
            raise CaptureError(f"the two lengths of the block at byte {offset} differ")

        frame, captured, time_ms = None, 0, None
        if is_section:
            pass
        elif block_type == PCAPNG_INTERFACE:
            link_type, snap_length = struct.unpack_from(order + "H2xI", data, offset + 8)
            _check_link_type(link_type)
            # Zero means "no limit"
            snap_lengths.append(snap_length or MAX_CAPTURED_LENGTH)
            clocks.append(_interface_clock(data, offset + 16, end - 4, order))
        elif block_type == PCAPNG_ENHANCED_PACKET:
            interface, high, low, captured = struct.unpack_from(order + "IIII", data, offset + 8)
            if interface >= len(clocks):
                raise CaptureError(f"packet of an unknown interface at byte {offset}")
            per_second, offset_seconds = clocks[interface]
            time_ms = _to_milliseconds((high << 32 | low) + offset_seconds * per_second, per_second)
            frame = offset + 28
        elif block_type == PCAPNG_SIMPLE_PACKET:
            if not snap_lengths:
                raise CaptureError(f"packet before any interface at byte {offset}")
            original = struct.unpack_from(order + "I", data, offset + 8)[0]
            captured = min(original, snap_lengths[0])
            frame = offset + 12
        if frame is not None:
            _check_captured_length(captured, offset)
            if frame + captured > end - 4:
                raise CaptureError(f"packet larger than its block at byte {offset}")
        yield end, frame, captured, time_ms
        offset = end


def iter_records(data) -> Iterator[Record]:
    """Yield the complete records of a capture; the format comes from the magic number."""
    magic = bytes(data[:4])
    if magic in PCAP_MAGICS:
        return _classic_records(data, PCAP_MAGICS[magic])
    if magic == PCAPNG_MAGIC:
        return _pcapng_records(data)
    raise CaptureError(f"unknown capture format, magic number {magic.hex()}")


def _classify_ipv4(data, start: int, end: int) -> str:
    """Classify the IPv4 packet found between two offsets."""
    if end - start < 20:
        return "malformed"
    header_length = (data[start] & 0x0F) * 4
    total_length, fragment = struct.unpack_from("!H2xH", data, start + 2)
    if header_length < 20 or header_length > end - start or total_length < header_length:
        return "malformed"
    protocol = data[start + 9]
    # NFStream always looks inside IP-in-IP packets, so do the same
    if protocol in (PROTO_IPV4_INSIDE, PROTO_IPV6_INSIDE) and not fragment & 0x1FFF:
        return _classify_ip(data, start + header_length, end)
    if fragment & 0x1FFF:
        return "ipv4_later_fragment"
    # Bit 0x2000 is "more fragments": this packet is the first piece
    return "ipv4_first_fragment" if fragment & 0x2000 else "ipv4"


def _classify_ipv6(data, start: int, end: int) -> str:
    """Classify the IPv6 packet found between two offsets, following its extension headers."""
    if end - start < 40:
        return "malformed"
    payload_length, next_header = struct.unpack_from("!HB", data, start + 4)
    if start + 40 + payload_length > end:
        return "malformed"
    position = start + 40
    category = "ipv6"
    while next_header in IPV6_EXTENSIONS or next_header == IPV6_FRAGMENT:
        if position + 8 > end:
            return "malformed"
        extension = next_header
        next_header, length_field = data[position], data[position + 1]
        if extension == IPV6_FRAGMENT:
            fragment = struct.unpack_from("!H", data, position + 2)[0]
            # The upper 13 bits are the fragment offset
            if fragment >> 3:
                return "ipv6_later_fragment"
            category = "ipv6_first_fragment"
            position += 8
        elif extension == IPV6_AUTHENTICATION:
            position += (length_field + 2) * 4
        else:
            position += (length_field + 1) * 8
        if position > end:
            return "malformed"
    if next_header in (PROTO_IPV4_INSIDE, PROTO_IPV6_INSIDE):
        return _classify_ip(data, position, end)
    return category


def _classify_ip(data, start: int, end: int) -> str:
    """Classify an IP packet from the version written in its first byte."""
    version = data[start] >> 4 if start < end else None
    if version == 4:
        return _classify_ipv4(data, start, end)
    if version == 6:
        return _classify_ipv6(data, start, end)
    return "malformed"


def classify_frame(data, start: int, length: int) -> str:
    """Return the category of one Linux cooked frame, using its headers only."""
    end = start + length
    if length < SLL_HEADER_SIZE:
        return "malformed"
    ether_type = struct.unpack_from("!H", data, start + SLL_PROTOCOL_OFFSET)[0]
    position = start + SLL_HEADER_SIZE
    # A VLAN tag is 4 bytes and ends with the real protocol number
    while ether_type == ETHERTYPE_VLAN:
        if position + 4 > end:
            return "malformed"
        ether_type = struct.unpack_from("!H", data, position + 2)[0]
        position += 4
    if ether_type == ETHERTYPE_ARP:
        return "arp"
    if ether_type not in (ETHERTYPE_IPV4, ETHERTYPE_IPV6):
        return "other_non_ip"
    announced_version = 4 if ether_type == ETHERTYPE_IPV4 else 6
    if position >= end or data[position] >> 4 != announced_version:
        return "malformed"
    return _classify_ip(data, position, end)


def summarize_capture(path: Path) -> CaptureSummary:
    """Classify every complete packet, note their time range and find where the last record ends."""
    if path.stat().st_size == 0:
        raise CaptureError(f"{path.name} is empty")
    counts = Counter(dict.fromkeys(CATEGORIES, 0))
    complete_size = 0
    first_ms = last_ms = None
    # mmap reads the file on demand, so a 1 GB capture is never copied into memory
    with open(path, "rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
        for complete_size, frame, captured, time_ms in iter_records(data):
            if frame is not None:
                counts[classify_frame(data, frame, captured)] += 1
            if time_ms is not None:
                rounded_up, rounded_down = time_ms
                first_ms = rounded_up if first_ms is None else min(first_ms, rounded_up)
                last_ms = rounded_down if last_ms is None else max(last_ms, rounded_down)
    if complete_size == 0:
        raise CaptureError(f"{path.name} stops inside its file header")
    return CaptureSummary(dict(counts), complete_size, first_ms, last_ms)
