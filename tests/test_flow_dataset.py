"""Check how raw nDPI values, identifiers and times enter the global split."""

import os

import numpy as np
import pandas as pd
import pytest

from flowclass import config, dataset, extract, splits


def flow(number, start, end, protocol=6, ports=(8000, 80), reverse=False):
    endpoints = [("10.0.0.1", ports[0]), ("10.0.0.2", ports[1])]
    if reverse:
        endpoints.reverse()
    return dict(
        flow_id=number,
        trace=number,
        src_ip=endpoints[0][0],
        src_port=endpoints[0][1],
        dst_ip=endpoints[1][0],
        dst_port=endpoints[1][1],
        protocol=protocol,
        bidirectional_first_seen_ms=start,
        bidirectional_last_seen_ms=end,
        application_name="HTTP.BitTorrent" if number % 2 else "SSH",
        label=number % 2,
    )


def test_application_mapping_uses_master_only():
    names = pd.Series([
        "HTTP.BitTorrent", "TLS.HTTP", "IMAP", "IMAPS", "DNS.Google", "SMTP", "SMTPS",
        "ICMP", "SSH", "FTP_CONTROL", "FTP_DATA", "FTP", "Unknown", None, "HTTPS", "HTTP2",
    ])
    assert dataset.applications(names).tolist() == [
        "HTTP", "OTHER", "IMAP", "IMAP", "DNS", "SMTP", "SMTP",
        "ICMP", "SSH", "FTP", "FTP", "FTP", "OTHER", "OTHER", "OTHER", "OTHER",
    ]


def test_cross_trace_active_timeout_and_bidirectional_ports():
    flows = pd.DataFrame([
        flow(1, 0, 120_000),
        flow(2, 120_001, 121_000, reverse=True),
        flow(3, 900_000, 901_000),
        flow(4, 0, 1, protocol=17),
        flow(5, 0, 1, ports=(80, 8000)),
        flow(6, 900_000, 901_000, ports=(0, 0)),
        flow(7, 0, 1, ports=(0, 0)),
    ])
    groups = dataset.connection_groups(flows)
    assert groups.tolist() == [1, 1, 1, 4, 5, 6, 6]
    shuffled = dataset.connection_groups(flows.sample(frac=1, random_state=7))
    pd.testing.assert_series_equal(groups, shuffled.sort_index())


def test_portless_chain_is_inclusive_and_uses_latest_end_per_address_pair():
    flows = pd.DataFrame([
        flow(1, 0, 100_000, 1),
        flow(2, 500, 501, 1),
        flow(3, 160_000, 162_000, 1, reverse=True),
        flow(4, 222_000, 223_000, 1),
        flow(5, 283_001, 284_000, 1),
        flow(6, 200_000, 500_000, 1) | {"dst_ip": "10.0.0.3"},
    ])
    assert dataset.connection_groups(flows).tolist() == [1, 1, 1, 1, 5, 6]


def test_scope_uses_latest_ground_truth_end_and_flow_start_without_relabelling():
    flows = pd.DataFrame([flow(1, 11, 12), flow(2, 10, 20), flow(3, 9, 10)])
    truth = pd.DataFrame({"last_timestamp_ms": [10, 5]})
    data = dataset.prepare_dataset(flows, truth)
    assert data.scope.tolist() == ["later", "covered", "covered"]
    assert data.label.tolist() == [1, 0, 1]
    assert data.group_id.nunique() == 1


@pytest.mark.parametrize("missing", ["HTTP", "SSH"])
def test_required_applications_are_checked_globally(missing):
    flows = pd.DataFrame([flow(1, 0, 1), flow(2, 1, 2)])
    flows.loc[flows.application_name.str.startswith(missing), "application_name"] = "DNS"
    with pytest.raises(ValueError, match=missing):
        dataset.prepare_dataset(flows, pd.DataFrame({"last_timestamp_ms": [1]}))


def test_features_are_exactly_the_allowed_numeric_measurements():
    allowed = {
        f"{direction}_{name}"
        for direction in ("bidirectional", "src2dst", "dst2src")
        for name in (
            "duration_ms", "packets", "bytes", "min_ps", "mean_ps", "stddev_ps", "max_ps",
            "min_piat_ms", "mean_piat_ms", "stddev_piat_ms", "max_piat_ms", "syn_packets",
            "cwr_packets", "ece_packets", "urg_packets", "ack_packets", "psh_packets", "rst_packets", "fin_packets",
        )
    } | {"src_fan_in", "src_fan_out", "dst_fan_in", "dst_fan_out"}
    metadata = ["src_mac", "dst_mac", "group_id", "label", "match", "scope", "application", "fold", "future_numeric"]
    columns = [*extract.FLOW_SCHEMA.names, *dataset.FAN_FEATURES, *metadata]
    flows = pd.DataFrame([np.arange(len(columns))], columns=columns)
    values = dataset.features(flows)
    assert set(values) == allowed and len(values.columns) == 61
    pd.testing.assert_frame_equal(values, flows[values.columns])
    with pytest.raises(ValueError, match="numeric"):
        dataset.features(flows.assign(src_fan_in="text"))
    with pytest.raises(KeyError):
        dataset.features(flows.drop(columns="dst_fan_out"))


@pytest.mark.skipif(os.environ.get("FLOWCLASS_REQUIRE_DATA") != "1", reason="private capture required")
def test_real_ndpi_names_and_split_from_validated_cache(tmp_path):
    extract.run(config.DATASET_ZIP, tmp_path, [1], max_mb=100)
    data = dataset.load_dataset(cache_root=tmp_path, numbers=[1], max_mb=100)
    observed = data.groupby("application_name").application.first().to_dict()
    assert observed["HTTP.BitTorrent"] == "HTTP"
    assert observed["IMAPS"] == "IMAP"
    assert observed["FTP_CONTROL"] == observed["FTP_DATA"] == "FTP"
    assert observed["BitTorrent"] == "OTHER"
    split = splits.make_split(data)
    assert len(split.rows) == len(data)
    assert split.rows.groupby("group_id").fold.nunique().max() == 1
