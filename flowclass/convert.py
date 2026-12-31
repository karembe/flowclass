"""We rewrite any common capture in the link format the detector was trained on."""

import mmap
import struct
from collections.abc import Iterator
from pathlib import Path

from flowclass import packets
from flowclass.packets import CaptureError

LINKTYPE_ETHERNET = 1
LINKTYPE_RAW = 101
LINKTYPE_LINUX_SLL2 = 276

# Position of the EtherType and size of the header, for each link type
HEADERS = {
    LINKTYPE_ETHERNET: (12, 14),
    packets.LINKTYPE_LINUX_SLL: (packets.SLL_PROTOCOL_OFFSET, packets.SLL_HEADER_SIZE),
    LINKTYPE_LINUX_SLL2: (0, 20),
    LINKTYPE_RAW: (None, 0),
}


def link_type(data) -> tuple[int, str]:
    """Read the link type and the byte order of a capture, from its first interface."""
    magic = bytes(data[:4])
    if magic in packets.PCAP_MAGICS and len(data) >= packets.PCAP_HEADER_SIZE:
        order = packets.PCAP_MAGICS[magic]
        return struct.unpack_from(order + "I", data, 20)[0], order
    if magic == packets.PCAPNG_MAGIC:
        order, offset = packets.PCAPNG_BYTE_ORDERS.get(bytes(data[8:12])), 0
        while order and offset + packets.PCAPNG_MIN_BLOCK_SIZE <= len(data):
            block, length = struct.unpack_from(order + "II", data, offset)
            if block == packets.PCAPNG_INTERFACE:
                return struct.unpack_from(order + "H", data, offset + 8)[0], order
            if length < packets.PCAPNG_MIN_BLOCK_SIZE:
                break
            offset += length
    raise CaptureError("not a readable pcap or pcapng capture")


def cooked_frames(data, kind: int, order: str) -> Iterator[tuple[int, int, bytes]]:
    """Give the time, the real size and the content of each packet with a Linux cooked header."""
    type_offset, header_size = HEADERS[kind]
    for _, frame, captured, time_ms in packets.iter_records(data, kind):
        if frame is None or captured <= header_size:
            continue
        if time_ms is None:
            raise CaptureError("this capture has packets without a time")
        start, end = frame + header_size, frame + captured
        if type_offset is None:
            ether_type = packets.ETHERTYPE_IPV6 if data[start] >> 4 == 6 else packets.ETHERTYPE_IPV4
        else:
            ether_type = struct.unpack_from("!H", data, frame + type_offset)[0]
        # In both formats, the size before truncation is just before the packet
        original = max(captured, struct.unpack_from(order + "I", data, frame - 4)[0])
        header = struct.pack("!HHH8sH", 0, 1, 6, bytes(8), ether_type)
        # We keep the Ethernet padding, because the training captures have it too
        yield time_ms[1], packets.SLL_HEADER_SIZE - header_size + original, header + data[start:end]


def to_cooked(source: Path, target: Path) -> int:
    """Write the capture with Linux cooked headers and return its number of packets."""
    if source.stat().st_size == 0:
        raise CaptureError(f"{source.name} is empty")
    count = 0
    with open(source, "rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
        kind, order = link_type(data)
        if kind not in HEADERS:
            raise CaptureError(f"unsupported link type {kind}, supported: {sorted(HEADERS)}")
        with open(target, "wb") as output:
            output.write(
                struct.pack("<IHHiIII", 0xA1B2C3D4, 2, 4, 0, 0, packets.MAX_CAPTURED_LENGTH, packets.LINKTYPE_LINUX_SLL)
            )
            for time_ms, size, content in cooked_frames(data, kind, order):
                seconds, rest = divmod(time_ms, 1000)
                output.write(struct.pack("<IIII", seconds, rest * 1000, len(content), size))
                output.write(content)
                count += 1
    return count
