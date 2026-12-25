"""Write tiny capture files (classic pcap and pcapng) with link type 113, using only struct.

The helper builds Linux cooked (SLL) frames carrying IPv4 with TCP or UDP, so tests
know the exact packets and flows that NFStream must find.
"""

import struct
from dataclasses import dataclass
from pathlib import Path

# Link type 113 is LINUX_SLL (Linux cooked capture)
LINKTYPE_LINUX_SLL = 113
SNAPLEN = 65535

# Classic pcap magic number for microsecond timestamps
PCAP_MAGIC = 0xA1B2C3D4

# pcapng block types
PCAPNG_SECTION_HEADER = 0x0A0D0D0A
PCAPNG_INTERFACE_DESCRIPTION = 0x00000001
PCAPNG_ENHANCED_PACKET = 0x00000006
PCAPNG_BYTE_ORDER_MAGIC = 0x1A2B3C4D

IP_PROTO = {"tcp": 6, "udp": 17}
TCP_SYN = 0x02
TCP_ACK = 0x10


@dataclass(frozen=True)
class Packet:
    """One IPv4 packet to write: time, endpoints, protocol and payload size."""

    timestamp: float
    src: str
    dst: str
    sport: int
    dport: int
    proto: str
    payload_len: int = 0
    tcp_flags: int = TCP_ACK


def _ipv4_bytes(address: str) -> bytes:
    """Convert a dotted IPv4 address to 4 bytes."""
    return bytes(int(part) for part in address.split("."))


def _transport_header(packet: Packet) -> bytes:
    """Build the TCP or UDP header followed by the payload."""
    payload = b"x" * packet.payload_len
    if packet.proto == "tcp":
        # sport, dport, seq, ack, data offset 5 words, flags, window, checksum, urgent
        header = struct.pack(
            "!HHIIHHHH", packet.sport, packet.dport, 0, 0, (5 << 12) | packet.tcp_flags, 8192, 0, 0
        )
    else:
        # sport, dport, length including this 8-byte header, checksum
        header = struct.pack("!HHHH", packet.sport, packet.dport, 8 + packet.payload_len, 0)
    return header + payload


def _sll_frame(packet: Packet) -> bytes:
    """Build a Linux cooked header, an IPv4 header and the transport segment."""
    transport = _transport_header(packet)
    # version 4 with 5-word header, total length, id, flags (don't fragment), TTL 64, protocol
    ip_header = struct.pack(
        "!BBHHHBBH4s4s",
        0x45,
        0,
        20 + len(transport),
        0,
        0x4000,
        64,
        IP_PROTO[packet.proto],
        0,
        _ipv4_bytes(packet.src),
        _ipv4_bytes(packet.dst),
    )
    # packet type outgoing, ARPHRD ethernet, address length 6, 8-byte address field, protocol IPv4
    sll_header = struct.pack("!HHH8sH", 4, 1, 6, b"\x00" * 8, 0x0800)
    return sll_header + ip_header + transport


def _timestamp_parts(timestamp: float) -> tuple[int, int]:
    """Split a timestamp in seconds into whole seconds and microseconds."""
    seconds = int(timestamp)
    return seconds, int(round((timestamp - seconds) * 1_000_000))


def write_classic_pcap(path: Path, packets: list[Packet]) -> Path:
    """Write packets to a classic pcap file with link type 113."""
    with open(path, "wb") as handle:
        # magic, version 2.4, timezone, sigfigs, snaplen, link type
        handle.write(struct.pack("<IHHiIII", PCAP_MAGIC, 2, 4, 0, 0, SNAPLEN, LINKTYPE_LINUX_SLL))
        for packet in packets:
            frame = _sll_frame(packet)
            seconds, microseconds = _timestamp_parts(packet.timestamp)
            # record header: timestamp, captured length, original length
            handle.write(struct.pack("<IIII", seconds, microseconds, len(frame), len(frame)))
            handle.write(frame)
    return path


def _pcapng_block(block_type: int, body: bytes) -> bytes:
    """Wrap a body in a pcapng block; the length is repeated at both ends."""
    # padding to a multiple of 4 bytes is required by the format
    padding = b"\x00" * (-len(body) % 4)
    total = 12 + len(body) + len(padding)
    return struct.pack("<II", block_type, total) + body + padding + struct.pack("<I", total)


def write_pcapng(path: Path, packets: list[Packet]) -> Path:
    """Write packets to a pcapng file with link type 113 and microsecond timestamps."""
    # section header: byte order magic, version 1.0, section length unknown (-1)
    section = struct.pack("<IHHq", PCAPNG_BYTE_ORDER_MAGIC, 1, 0, -1)
    # interface description: link type, reserved, snaplen
    interface = struct.pack("<HHI", LINKTYPE_LINUX_SLL, 0, SNAPLEN)
    blocks = [_pcapng_block(PCAPNG_SECTION_HEADER, section), _pcapng_block(PCAPNG_INTERFACE_DESCRIPTION, interface)]
    for packet in packets:
        frame = _sll_frame(packet)
        # pcapng stores one 64-bit timestamp in microseconds, split into high and low words
        ticks = int(round(packet.timestamp * 1_000_000))
        body = struct.pack("<IIIII", 0, ticks >> 32, ticks & 0xFFFFFFFF, len(frame), len(frame)) + frame
        blocks.append(_pcapng_block(PCAPNG_ENHANCED_PACKET, body))
    with open(path, "wb") as handle:
        handle.write(b"".join(blocks))
    return path


# Known scenario: two flows, five packets in total
TCP_FLOW_PACKETS = [
    Packet(0.0, "10.0.0.1", "10.0.0.2", 40000, 80, "tcp", 0, TCP_SYN),
    Packet(0.1, "10.0.0.2", "10.0.0.1", 80, 40000, "tcp", 20, TCP_ACK),
    Packet(0.2, "10.0.0.1", "10.0.0.2", 40000, 80, "tcp", 5, TCP_ACK),
]
UDP_FLOW_PACKETS = [
    Packet(1.0, "10.0.0.1", "10.0.0.3", 5353, 53, "udp", 30),
    Packet(1.05, "10.0.0.3", "10.0.0.1", 53, 5353, "udp", 60),
]
KNOWN_PACKETS = TCP_FLOW_PACKETS + UDP_FLOW_PACKETS
EXPECTED_FLOW_COUNT = 2
EXPECTED_PACKET_COUNT = 5
