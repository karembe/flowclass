"""Check the independent packet counter on hand-made captures."""

import struct
from dataclasses import replace

import pytest

from flowclass.packets import CATEGORIES, CaptureError, classify_frame, summarize_capture
from tests.pcap_writer import (
    KNOWN_PACKETS,
    LINKTYPE_LINUX_SLL,
    PCAP_MAGIC,
    SNAPLEN,
    _sll_frame,
    write_classic_pcap,
    write_pcapng,
)

WRITERS = [write_classic_pcap, write_pcapng]


def sll(ether_type: int, payload: bytes) -> bytes:
    """Linux cooked frame with a free protocol number and payload."""
    return struct.pack("!HHH8sH", 0, 1, 6, b"\x00" * 8, ether_type) + payload


def ipv4(fragment: int = 0, protocol: int = 17, payload: bytes = b"\x00" * 16, first_byte: int = 0x45) -> bytes:
    """IPv4 packet with a free fragment field."""
    header = struct.pack(
        "!BBHHHBBH4s4s", first_byte, 0, 20 + len(payload), 1, fragment, 64, protocol, 0, b"\x0a\0\0\1", b"\x0a\0\0\2"
    )
    return header + payload


def ipv6(next_header: int = 17, payload: bytes = b"\x00" * 16) -> bytes:
    """IPv6 packet with a free next header."""
    return struct.pack("!IHBB", 6 << 28, len(payload), next_header, 64) + b"\x01" * 16 + b"\x02" * 16 + payload


def ipv6_fragment(offset: int) -> bytes:
    """IPv6 packet with a fragment header; the offset is in units of 8 bytes."""
    return ipv6(44, struct.pack("!BBHI", 17, 0, (offset << 3) | 1, 7) + b"\x00" * 16)


FRAMES = {
    "ipv4": [sll(0x0800, ipv4()), sll(0x8100, b"\x00\x05\x08\x00" + ipv4()), sll(0x0800, ipv4(protocol=4, payload=ipv4()))],
    "ipv4_first_fragment": [sll(0x0800, ipv4(fragment=0x2000))],
    "ipv4_later_fragment": [sll(0x0800, ipv4(fragment=0x2003)), sll(0x0800, ipv4(fragment=5))],
    "ipv6": [sll(0x86DD, ipv6()), sll(0x86DD, ipv6(0, b"\x11" + b"\x00" * 23))],
    "ipv6_first_fragment": [sll(0x86DD, ipv6_fragment(0))],
    "ipv6_later_fragment": [sll(0x86DD, ipv6_fragment(9))],
    "arp": [sll(0x0806, b"\x00\x01\x08\x00\x06\x04\x00\x01" + b"\x00" * 20)] * 3,
    "other_non_ip": [sll(0x88CC, b"\x02" * 40)],
    "malformed": [
        b"\x00" * 10,
        sll(0x0800, ipv4()[:12]),
        sll(0x0800, ipv4(first_byte=0x43)),
        sll(0x0800, ipv6()),
        sll(0x86DD, ipv6()[:50]),
    ],
}


def write_frames(path, frames):
    """Write raw frames to a classic pcap."""
    content = struct.pack("<IHHiIII", PCAP_MAGIC, 2, 4, 0, 0, SNAPLEN, LINKTYPE_LINUX_SLL)
    for frame in frames:
        content += struct.pack("<IIII", 1, 0, len(frame), len(frame)) + frame
    path.write_bytes(content)
    return path


@pytest.mark.parametrize("category", CATEGORIES)
def test_each_frame_gets_its_category(category):
    """Every hand-made frame is recognised from its headers."""
    for frame in FRAMES[category]:
        assert classify_frame(frame, 0, len(frame)) == category


def test_mixed_capture_has_exact_counts(tmp_path):
    """A capture mixing IP, ARP, fragments and damaged packets gives the exact counts."""
    frames = [frame for group in FRAMES.values() for frame in group]
    summary = summarize_capture(write_frames(tmp_path / "mixed.pcap", frames))
    assert summary.counts == {category: len(group) for category, group in FRAMES.items()}
    assert summary.total == len(frames)
    assert summary.expected_in_flows == 7


@pytest.mark.parametrize("write", WRITERS)
def test_cut_keeps_exactly_the_complete_packets(write, tmp_path):
    """Whatever the byte where the file is cut, only the packets complete before it are counted."""
    ends = [
        write(tmp_path / "part", KNOWN_PACKETS[:count]).stat().st_size for count in range(len(KNOWN_PACKETS) + 1)
    ]
    content = write(tmp_path / "whole", KNOWN_PACKETS).read_bytes()
    cut_file = tmp_path / "cut"
    for size in range(ends[0], len(content) + 1):
        cut_file.write_bytes(content[:size])
        summary = summarize_capture(cut_file)
        complete = sum(end <= size for end in ends) - 1
        assert (summary.total, summary.complete_size) == (complete, ends[complete])


def test_big_endian_capture_is_read(tmp_path):
    """The magic number also gives the byte order."""
    frame = _sll_frame(KNOWN_PACKETS[0])
    header = struct.pack(">IHHiIII", PCAP_MAGIC, 2, 4, 0, 0, SNAPLEN, LINKTYPE_LINUX_SLL)
    path = tmp_path / "big.pcap"
    path.write_bytes(header + struct.pack(">IIII", 1, 0, len(frame), len(frame)) + frame)
    assert summarize_capture(path).counts["ipv4"] == 1


@pytest.mark.parametrize("writer", [write_classic_pcap, write_pcapng])
def test_time_range_covers_all_packets_in_any_order(writer, tmp_path):
    packets = [replace(KNOWN_PACKETS[0], timestamp=timestamp) for timestamp in (20.5, 10.25, 30.125)]
    summary = summarize_capture(writer(tmp_path / "times.pcap", packets))
    assert (summary.first_ms, summary.last_ms) == (10_250, 30_125)


@pytest.mark.parametrize("writer", [write_classic_pcap, write_pcapng])
def test_time_range_is_rounded_inwards(writer, tmp_path):
    """The range must not include a millisecond that starts before the first packet or ends after the last."""
    packets = [replace(KNOWN_PACKETS[0], timestamp=timestamp) for timestamp in (10.0005, 20.0005)]
    summary = summarize_capture(writer(tmp_path / "times.pcap", packets))
    assert (summary.first_ms, summary.last_ms) == (10_001, 20_000)


@pytest.mark.parametrize(
    ("nanoseconds", "expected"), [(250_000_000, (5250, 5250)), (250_000_001, (5251, 5250)), (999_999_999, (6000, 5999))]
)
def test_nanosecond_classic_capture_times(nanoseconds, expected, tmp_path):
    frame = _sll_frame(KNOWN_PACKETS[0])
    header = struct.pack("<IHHiIII", 0xA1B23C4D, 2, 4, 0, 0, SNAPLEN, LINKTYPE_LINUX_SLL)
    path = tmp_path / "nano.pcap"
    path.write_bytes(header + struct.pack("<IIII", 5, nanoseconds, len(frame), len(frame)) + frame)
    summary = summarize_capture(path)
    assert (summary.first_ms, summary.last_ms) == expected


def test_pcapng_time_resolution_and_offset(tmp_path):
    """Times in milliseconds, shifted by 100 seconds, as set by the interface options."""

    def block(block_type, body):
        body += bytes(-len(body) % 4)
        length = struct.pack("<I", len(body) + 12)
        return struct.pack("<I", block_type) + length + body + length

    frame = _sll_frame(KNOWN_PACKETS[0])
    options = struct.pack("<HHB3x", 9, 1, 3) + struct.pack("<HHq", 14, 8, 100) + struct.pack("<HH", 0, 0)
    path = tmp_path / "options.pcapng"
    path.write_bytes(
        block(0x0A0D0D0A, struct.pack("<IHHq", 0x1A2B3C4D, 1, 0, -1))
        + block(1, struct.pack("<HHI", LINKTYPE_LINUX_SLL, 0, SNAPLEN) + options)
        + block(6, struct.pack("<IIIII", 0, 0, 2500, len(frame), len(frame)) + frame)
    )
    assert summarize_capture(path).first_ms == 102_500


@pytest.mark.parametrize(
    "content",
    [
        b"",
        b"not a capture file at all",
        struct.pack("<IHHi", PCAP_MAGIC, 2, 4, 0),
        struct.pack("<IHHiIII", PCAP_MAGIC, 2, 4, 0, 0, SNAPLEN, 1),
        struct.pack("<IHHiIII", PCAP_MAGIC, 2, 4, 0, 0, SNAPLEN, 113) + b"\xff" * 16,
    ],
    ids=["empty", "unknown magic", "cut header", "other link type", "damaged length"],
)
def test_unusable_capture_is_refused(content, tmp_path):
    """A damaged or unsupported file gives a clear error, never a wrong count."""
    path = tmp_path / "bad.pcap"
    path.write_bytes(content)
    with pytest.raises(CaptureError):
        summarize_capture(path)
