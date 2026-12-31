"""We create small captures to know the exact expected result."""

import struct
from dataclasses import dataclass
from pathlib import Path

LINKTYPE_LINUX_SLL = 113
SNAPLEN = 65535

PCAP_MAGIC = 0xA1B2C3D4

PCAPNG_SECTION_HEADER = 0x0A0D0D0A
PCAPNG_INTERFACE_DESCRIPTION = 0x00000001
PCAPNG_ENHANCED_PACKET = 0x00000006
PCAPNG_BYTE_ORDER_MAGIC = 0x1A2B3C4D

IP_PROTO = {"tcp": 6, "udp": 17}
TCP_SYN = 0x02
TCP_ACK = 0x10


@dataclass(frozen=True)
class Packet:
    """One packet to write."""

    timestamp: float
    src: str
    dst: str
    sport: int
    dport: int
    proto: str
    payload_len: int = 0
    tcp_flags: int = TCP_ACK


def _ipv4_bytes(address: str) -> bytes:
    return bytes(int(part) for part in address.split("."))


def _transport_header(packet: Packet) -> bytes:
    payload = b"x" * packet.payload_len
    if packet.proto == "tcp":
        # ports, seq, ack, size, flags, window, checksum, urgent
        header = struct.pack(
            "!HHIIHHHH", packet.sport, packet.dport, 0, 0, (5 << 12) | packet.tcp_flags, 8192, 0, 0
        )
    else:
        # ports, length, checksum
        header = struct.pack("!HHHH", packet.sport, packet.dport, 8 + packet.payload_len, 0)
    return header + payload


def _sll_frame(packet: Packet) -> bytes:
    transport = _transport_header(packet)
    # IPv4 header without options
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
    sll_header = struct.pack("!HHH8sH", 4, 1, 6, b"\x00" * 8, 0x0800)
    return sll_header + ip_header + transport


def _timestamp_parts(timestamp: float) -> tuple[int, int]:
    seconds = int(timestamp)
    return seconds, int(round((timestamp - seconds) * 1_000_000))


def write_classic_pcap(path: Path, packets: list[Packet]) -> Path:
    with open(path, "wb") as handle:
        handle.write(struct.pack("<IHHiIII", PCAP_MAGIC, 2, 4, 0, 0, SNAPLEN, LINKTYPE_LINUX_SLL))
        for packet in packets:
            frame = _sll_frame(packet)
            seconds, microseconds = _timestamp_parts(packet.timestamp)
            # time and lengths
            handle.write(struct.pack("<IIII", seconds, microseconds, len(frame), len(frame)))
            handle.write(frame)
    return path


def _pcapng_block(block_type: int, body: bytes) -> bytes:
    # we fill up to 4 bytes
    padding = b"\x00" * (-len(body) % 4)
    total = 12 + len(body) + len(padding)
    return struct.pack("<II", block_type, total) + body + padding + struct.pack("<I", total)


def write_pcapng(path: Path, packets: list[Packet]) -> Path:
    section = struct.pack("<IHHq", PCAPNG_BYTE_ORDER_MAGIC, 1, 0, -1)
    interface = struct.pack("<HHI", LINKTYPE_LINUX_SLL, 0, SNAPLEN)
    blocks = [_pcapng_block(PCAPNG_SECTION_HEADER, section), _pcapng_block(PCAPNG_INTERFACE_DESCRIPTION, interface)]
    for packet in packets:
        frame = _sll_frame(packet)
        ticks = int(round(packet.timestamp * 1_000_000))
        body = struct.pack("<IIIII", 0, ticks >> 32, ticks & 0xFFFFFFFF, len(frame), len(frame)) + frame
        blocks.append(_pcapng_block(PCAPNG_ENHANCED_PACKET, body))
    with open(path, "wb") as handle:
        handle.write(b"".join(blocks))
    return path


# Two flows and five packets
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
