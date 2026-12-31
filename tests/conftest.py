"""Small captures shared by the tests."""

from pathlib import Path

import pytest

from tests.pcap_writer import KNOWN_PACKETS, write_classic_pcap, write_pcapng


@pytest.fixture
def classic_capture(tmp_path: Path) -> Path:
    return write_classic_pcap(tmp_path / "known.pcap", KNOWN_PACKETS)


@pytest.fixture
def pcapng_capture(tmp_path: Path) -> Path:
    return write_pcapng(tmp_path / "known.pcapng", KNOWN_PACKETS)
