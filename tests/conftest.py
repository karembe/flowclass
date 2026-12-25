"""Shared pytest fixtures: writes the known capture in both formats into a temporary folder."""

from pathlib import Path

import pytest

from tests.pcap_writer import KNOWN_PACKETS, write_classic_pcap, write_pcapng


@pytest.fixture
def classic_capture(tmp_path: Path) -> Path:
    """Known packets written as a classic pcap file."""
    return write_classic_pcap(tmp_path / "known.pcap", KNOWN_PACKETS)


@pytest.fixture
def pcapng_capture(tmp_path: Path) -> Path:
    """Known packets written as a pcapng file."""
    return write_pcapng(tmp_path / "known.pcapng", KNOWN_PACKETS)
