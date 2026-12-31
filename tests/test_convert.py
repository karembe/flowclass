"""Tests of the capture conversion."""

import struct

import pytest

from flowclass import convert
from flowclass.packets import CaptureError, summarize_capture
from tests.pcap_writer import KNOWN_PACKETS, PCAP_MAGIC, SNAPLEN, _sll_frame, write_classic_pcap, write_pcapng


def write_frames(path, frames, link_type):
    content = struct.pack("<IHHiIII", PCAP_MAGIC, 2, 4, 0, 0, SNAPLEN, link_type)
    for seconds, frame in enumerate(frames, start=1_700_000_000):
        content += struct.pack("<IIII", seconds, 0, len(frame), len(frame)) + frame
    path.write_bytes(content)
    return path


def frames_for(link_type):
    """The same packets with another link header."""
    headers = {
        convert.LINKTYPE_ETHERNET: b"\x02" * 12 + b"\x08\x00",
        convert.LINKTYPE_LINUX_SLL2: b"\x08\x00" + b"\x00" * 18,
        convert.LINKTYPE_RAW: b"",
    }
    return [headers[link_type] + _sll_frame(packet)[16:] for packet in KNOWN_PACKETS]


def payloads(path):
    data = path.read_bytes()
    with memoryview(data) as view:
        return [content[16:] for _, _, content in convert.cooked_frames(view.obj, 113, "<")]


@pytest.mark.parametrize("link_type", [1, 101, 276])
def test_every_link_type_gives_the_same_packets(tmp_path, link_type):
    source = write_frames(tmp_path / "in.pcap", frames_for(link_type), link_type)
    target = tmp_path / "out.pcap"
    assert convert.to_cooked(source, target) == len(KNOWN_PACKETS)
    assert payloads(target) == [_sll_frame(packet)[16:] for packet in KNOWN_PACKETS]
    assert summarize_capture(target).counts["ipv4"] == len(KNOWN_PACKETS)


@pytest.mark.parametrize("writer", [write_classic_pcap, write_pcapng])
def test_cooked_captures_keep_their_packets(tmp_path, writer):
    source = writer(tmp_path / "in", KNOWN_PACKETS)
    target = tmp_path / "out.pcap"
    assert convert.to_cooked(source, target) == len(KNOWN_PACKETS)
    assert payloads(target) == [_sll_frame(packet)[16:] for packet in KNOWN_PACKETS]


def test_ethernet_padding_is_kept_like_in_the_training_captures(tmp_path):
    frame = frames_for(convert.LINKTYPE_ETHERNET)[0] + b"\x00" * 6
    source = write_frames(tmp_path / "in.pcap", [frame], convert.LINKTYPE_ETHERNET)
    target = tmp_path / "out.pcap"
    convert.to_cooked(source, target)
    assert payloads(target) == [frame[14:]]


def test_real_size_is_kept_when_the_capture_is_truncated(tmp_path):
    frame = frames_for(convert.LINKTYPE_ETHERNET)[1]
    source = write_frames(tmp_path / "in.pcap", [frame[:-10]], convert.LINKTYPE_ETHERNET)
    content = bytearray(source.read_bytes())
    struct.pack_into("<I", content, 24 + 12, len(frame))
    source.write_bytes(content)
    target = tmp_path / "out.pcap"
    convert.to_cooked(source, target)
    captured, original = struct.unpack_from("<II", target.read_bytes(), 24 + 8)
    assert (captured, original) == (len(frame) - 10 + 2, len(frame) + 2)


@pytest.mark.parametrize("content", [b"", b"hello, this is not a capture"])
def test_other_files_are_refused(tmp_path, content):
    source = tmp_path / "in.pcap"
    source.write_bytes(content)
    with pytest.raises(CaptureError):
        convert.to_cooked(source, tmp_path / "out.pcap")


def test_unknown_link_type_is_refused(tmp_path):
    source = write_frames(tmp_path / "in.pcap", [b"x" * 40], 105)
    with pytest.raises(CaptureError, match="unsupported link type 105"):
        convert.to_cooked(source, tmp_path / "out.pcap")
