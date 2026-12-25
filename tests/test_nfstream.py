"""Run real NFStream on the known captures and check the exact flows it returns."""

import pytest
from nfstream import NFStreamer

from flowclass import config
from tests.pcap_writer import EXPECTED_FLOW_COUNT, EXPECTED_PACKET_COUNT


def _extract(path):
    """Extract flows with the project configuration (idle 60 s, active 120 s, statistics on)."""
    streamer = NFStreamer(
        source=str(path),
        idle_timeout=config.IDLE_TIMEOUT,
        active_timeout=config.ACTIVE_TIMEOUT,
        statistical_analysis=True,
    )
    return streamer.to_pandas()


@pytest.mark.parametrize("capture_name", ["classic_capture", "pcapng_capture"])
def test_nfstream_returns_expected_flows(capture_name, request):
    """Both formats give the two known flows with the exact packet total."""
    frame = _extract(request.getfixturevalue(capture_name))
    assert len(frame) == EXPECTED_FLOW_COUNT
    assert int(frame["bidirectional_packets"].sum()) == EXPECTED_PACKET_COUNT
    protocols = sorted(frame["protocol"].tolist())
    assert protocols == [6, 17]
    tcp = frame[frame["protocol"] == 6].iloc[0]
    assert (tcp["src_ip"], tcp["dst_ip"], tcp["dst_port"]) == ("10.0.0.1", "10.0.0.2", 80)
    assert int(tcp["bidirectional_packets"]) == 3
    udp = frame[frame["protocol"] == 17].iloc[0]
    assert (udp["src_ip"], udp["dst_ip"], udp["dst_port"]) == ("10.0.0.1", "10.0.0.3", 53)
    assert int(udp["bidirectional_packets"]) == 2
