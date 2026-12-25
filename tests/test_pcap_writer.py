"""Check that the test capture helper writes valid headers and every packet."""

import struct

from tests.pcap_writer import KNOWN_PACKETS, LINKTYPE_LINUX_SLL, PCAP_MAGIC


def test_classic_pcap_header_and_record_count(classic_capture):
    """The global header carries magic, link type 113 and the packet count is right."""
    data = classic_capture.read_bytes()
    magic, _, _, _, _, _, network = struct.unpack("<IHHiIII", data[:24])
    assert magic == PCAP_MAGIC
    assert network == LINKTYPE_LINUX_SLL
    offset, records = 24, 0
    while offset < len(data):
        _, _, captured, _ = struct.unpack("<IIII", data[offset : offset + 16])
        offset += 16 + captured
        records += 1
    assert records == len(KNOWN_PACKETS)


def test_pcapng_blocks_and_packet_count(pcapng_capture):
    """Blocks are read back in order: section header, interface with link type 113, then packets."""
    data = pcapng_capture.read_bytes()
    offset, types = 0, []
    while offset < len(data):
        block_type, total = struct.unpack("<II", data[offset : offset + 8])
        types.append(block_type)
        assert struct.unpack("<I", data[offset + total - 4 : offset + total])[0] == total
        offset += total
    assert types[0] == 0x0A0D0D0A
    assert types[1] == 1
    assert types[2:] == [6] * len(KNOWN_PACKETS)
    # The interface block starts where the section header block ends; its body begins with the link type
    interface_start = struct.unpack("<I", data[4:8])[0]
    interface_link_type = struct.unpack("<H", data[interface_start + 8 : interface_start + 10])[0]
    assert interface_link_type == LINKTYPE_LINUX_SLL
