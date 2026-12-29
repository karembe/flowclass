"""Labelling: hand-written cases, comparison with a slow naive version, speed and a real sample."""

import os
import struct
import time
import zipfile

import numpy as np
import pandas as pd
import pytest

from flowclass import config, extract, label
from tests.pcap_writer import Packet, write_classic_pcap

ATTACKER, VICTIM, OTHER = "175.45.176.1", "149.171.126.10", "59.166.0.1"
# A round second used as origin of the hand-written times
START = 1_421_931_000_000


def flow(first, last, src=ATTACKER, sport=1000, dst=VICTIM, dport=80, protocol=6, trace=1):
    """One flow; first and last are milliseconds after START."""
    return {
        "trace": trace,
        "src_ip": src,
        "src_port": sport,
        "dst_ip": dst,
        "dst_port": dport,
        "protocol": protocol,
        "bidirectional_first_seen_ms": START + first,
        "bidirectional_last_seen_ms": START + last,
    }


def row(first, last, src=ATTACKER, sport=1000, dst=VICTIM, dport=80, protocol=6):
    """One ground truth row; first and last are milliseconds after START."""
    return {
        "first_timestamp_ms": float(START + first),
        "last_timestamp_ms": float(START + last),
        "src_ip": src,
        "src_port": sport,
        "dst_ip": dst,
        "dst_port": dport,
        "protocol": protocol,
        "label": 1,
    }


def labelling(flows, rows, coverage=None):
    return label.label_flows(pd.DataFrame(flows), pd.DataFrame(rows), coverage)


def expect(result, matches):
    """Check the match and the label of every flow, in order."""
    assert result.flows["match"].tolist() == matches
    assert result.flows["label"].tolist() == [int(match != "unlabelled") for match in matches]


def test_forward_and_reversed_direction():
    reverse = flow(0, 500, src=VICTIM, sport=80, dst=ATTACKER, dport=1000)
    expect(labelling([flow(0, 500), reverse], [row(0, 1000)]), ["ambiguous", "ambiguous"])
    expect(labelling([reverse], [row(0, 1000)]), ["exact"])
    expect(labelling([flow(0, 500)], [row(0, 1000)]), ["exact"])


@pytest.mark.parametrize(
    "change", [{"sport": 1001}, {"dport": 81}, {"protocol": 17}, {"src": OTHER}, {"sport": 80, "dport": 1000}]
)
def test_another_tuple_is_not_labelled(change):
    expect(labelling([flow(0, 500, **change)], [row(0, 1000)]), ["unlabelled"])


def test_same_tuple_at_a_distant_time():
    result = labelling([flow(60_000, 61_000)], [row(0, 1000)])
    expect(result, ["unlabelled"])
    assert len(result.unmatched_rows) == 1
    assert result.counts["match_rate"] == 0


@pytest.mark.parametrize(
    ("first", "last", "match"),
    [
        (1500, 2000, "exact"),
        (2000, 2500, "exact"),
        (2001, 2500, "tolerance"),
        (3000, 3500, "tolerance"),
        (3001, 3500, "unlabelled"),
        (0, 1000, "exact"),
        (0, 999, "tolerance"),
        (-500, 0, "tolerance"),
        (-500, -1, "unlabelled"),
    ],
)
def test_tolerance_edges(first, last, match):
    expect(labelling([flow(first, last)], [row(1000, 2000)]), [match])


def test_adjacent_flows_reusing_a_tuple():
    """Only the overlapping flow is labelled; its neighbour is within the tolerance but refused."""
    result = labelling([flow(0, 900), flow(1500, 1800)], [row(0, 1000)])
    expect(result, ["exact", "unlabelled"])
    assert result.counts["neighbour_flows_refused"] == 1


def test_refused_neighbours_are_identified():
    flows = [flow(0, 900), flow(1500, 1800), flow(60_000, 61_000)]
    flows = [{"flow_id": number, **values} for number, values in enumerate(flows, start=7)]
    result = labelling(flows, [row(0, 1000)])
    assert result.flows.loc[result.flows["refused_neighbour"], "flow_id"].tolist() == [8]


def test_coverage_comes_from_all_packets_of_the_sample(tmp_path):
    """The last packet makes no flow, but the time up to it was read: the row before it counts."""
    start = START / 1000
    packets = [Packet(start + second, ATTACKER, VICTIM, 1000, 80, "udp") for second in (0, 1)]
    capture = write_classic_pcap(tmp_path / "trace_a_1.pcap", packets)
    # A cooked header announcing ARP, then an empty ARP body
    arp = bytes(14) + b"\x08\x06" + bytes(28)
    with open(capture, "ab") as handle:
        handle.write(struct.pack("<IIII", int(start) + 10, 0, len(arp), len(arp)) + arp)
    rows = pd.DataFrame([row(0, 1000, protocol=17), row(5000, 6000, protocol=17)])
    archive_path = tmp_path / "data.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.write(capture, "trace_a_1.pcap")
        archive.writestr("TRAIN.gt", rows.to_csv(index=False))
    extract.run(archive_path, tmp_path / "cache", max_mb=1)
    counts = label.run(archive_path, tmp_path / "cache", max_mb=1).counts
    assert counts["rows_matched"] == 1
    assert counts["rows_counted"] == 2
    assert counts["match_rate"] == 0.5


def test_row_starting_less_than_a_millisecond_before_the_sample_is_not_counted(tmp_path):
    """The first packet comes 500 microseconds after the row starts: the row is not fully covered."""
    frame = bytes(14) + b"\x08\x06" + bytes(28)
    udp = Packet(START / 1000 + 5, ATTACKER, VICTIM, 1000, 80, "udp")
    capture = write_classic_pcap(tmp_path / "trace_a_1.pcap", [udp])
    with open(capture, "ab") as handle:
        for second, microseconds in ((0, 500), (10, 500)):
            header = struct.pack("<IIII", START // 1000 + second, microseconds, len(frame), len(frame))
            handle.write(header + frame)
    rows = pd.DataFrame([row(0, 1000, sport=2000, protocol=17)])
    archive_path = tmp_path / "data.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        archive.write(capture, "trace_a_1.pcap")
        archive.writestr("TRAIN.gt", rows.to_csv(index=False))
    extract.run(archive_path, tmp_path / "cache", max_mb=1)
    counts = label.run(archive_path, tmp_path / "cache", max_mb=1).counts
    assert (counts["rows_counted"], counts["rows_outside_coverage"]) == (0, 1)
    assert counts["match_rate"] is None


def test_neighbour_labelled_by_its_own_row_is_not_refused():
    result = labelling([flow(0, 900), flow(1500, 1800)], [row(0, 1000), row(1500, 2000)])
    expect(result, ["exact", "exact"])
    assert result.counts["neighbour_flows_refused"] == 0


def test_one_row_spanning_two_flows_of_two_traces():
    result = labelling([flow(0, 900), flow(1500, 2500, trace=2)], [row(0, 2000)])
    expect(result, ["ambiguous", "ambiguous"])
    assert result.counts["rows_matched"] == 1
    assert result.counts["ambiguous_flows"] == 2


def test_tolerance_alone_can_reach_two_flows():
    result = labelling([flow(0, 500), flow(2000, 2500)], [row(1000, 1000)])
    expect(result, ["ambiguous", "ambiguous"])
    assert result.counts["rows_matched"] == 1
    assert result.counts["neighbour_flows_refused"] == 0


def test_several_rows_matching_one_flow():
    rows = [row(0, 1000), row(0, 1000), row(2000, 3000), row(1000, 1000, src=VICTIM, sport=80, dst=ATTACKER, dport=1000)]
    result = labelling([flow(0, 3000)], rows)
    expect(result, ["exact"])
    assert len(result.flows) == 1
    assert result.counts["duplicate_rows_dropped"] == 1
    assert result.counts["rows_counted"] == result.counts["rows_matched"] == 3


@pytest.mark.parametrize("protocol", [1, 89])
def test_protocols_without_ports(protocol):
    ports = {"sport": 0, "dport": 0, "protocol": protocol}
    reverse = flow(5000, 6000, src=VICTIM, dst=ATTACKER, **ports)
    result = labelling([flow(0, 500, **ports), reverse], [row(0, 1000, **ports), row(5000, 6000, **ports)])
    expect(result, ["exact", "exact"])


def test_rows_clipped_by_the_sample_boundary_are_not_counted():
    rows = [
        row(1000, 2000),
        row(-1000, 500, sport=1),
        row(9000, 11_000, sport=2),
        row(20_000, 21_000, sport=3),
        row(3000, 4000, sport=4),
    ]
    flows = [flow(1000, 2000), flow(0, 500, sport=1)]
    result = labelling(flows, rows, coverage=[(START, START + 10_000)])
    # The clipped row still labels its flow, it is only left out of the rate
    expect(result, ["exact", "exact"])
    assert result.counts["rows_outside_coverage"] == 3
    assert result.counts["rows_counted"] == 2
    assert result.counts["rows_matched"] == 1
    assert result.counts["match_rate"] == 0.5
    assert result.unmatched_rows["src_port"].tolist() == [2, 3, 4]
    assert result.unmatched_rows["inside_coverage"].tolist() == [False, False, True]
    assert result.counts["rows_unmatched"] == 3
    assert result.counts["rows_unmatched_inside_coverage"] == 1
    assert result.counts["rows_matched_outside_coverage"] == 1


def test_overlapping_samples_cover_a_row_but_a_gap_excludes_it():
    rows = [row(0, 3000), row(2000, 5000, sport=2)]
    coverage = [(START + 4000, START + 5000), (START + 1000, START + 3000), (START, START + 2000)]
    result = labelling([flow(0, 500)], rows, coverage)
    assert result.counts["rows_counted"] == result.counts["rows_matched"] == 1
    assert result.unmatched_rows["inside_coverage"].tolist() == [False]


def test_attacker_flows_before_and_after_the_last_ground_truth_time():
    flows = [
        flow(0, 500),
        flow(100, 200, sport=1),
        flow(200, 300, src=VICTIM, dst=ATTACKER, sport=2),
        flow(5000, 5100, sport=3),
        flow(5000, 5100, src=OTHER),
    ]
    counts = labelling(flows, [row(0, 1000)]).counts
    assert counts["unlabelled_attacker_flows_before_last_time"] == 2
    assert counts["unlabelled_attacker_flows_after_last_time"] == 1
    assert counts["unverified_negative_flows"] == 4
    listed = labelling(flows, [row(0, 1000)]).flows["unlabelled_attacker"].tolist()
    assert listed == ["", "before_last_time", "before_last_time", "after_last_time", ""]


def test_ground_truth_with_an_empty_value_is_refused():
    content = pd.DataFrame([row(0, 1000, src=None)]).to_csv(index=False).encode()
    with pytest.raises(ValueError, match="empty"):
        label.parse_ground_truth(content)


def naive_labelling(flows, rows):
    """The same rules written as plain loops over all pairs: slow but easy to check by eye."""

    def same_tuple(one, two):
        ends_one = [(one["src_ip"], one["src_port"]), (one["dst_ip"], one["dst_port"])]
        ends_two = [(two["src_ip"], two["src_port"]), (two["dst_ip"], two["dst_port"])]
        return one["protocol"] == two["protocol"] and ends_two in (ends_one, ends_one[::-1])

    def near(one_flow, one_row, tolerance):
        return (
            one_flow["bidirectional_first_seen_ms"] <= one_row["last_timestamp_ms"] + tolerance
            and one_flow["bidirectional_last_seen_ms"] >= one_row["first_timestamp_ms"] - tolerance
        )

    unique_rows = [dict(values) for values in dict.fromkeys(tuple(r.items()) for r in rows)]
    found = [[] for _ in flows]
    unmatched, within_tolerance = 0, set()
    for one_row in unique_rows:
        candidates = [i for i, f in enumerate(flows) if same_tuple(f, one_row)]
        close = [i for i in candidates if near(flows[i], one_row, 1000)]
        overlapping = [i for i in close if near(flows[i], one_row, 0)]
        chosen = overlapping or close
        within_tolerance.update(close)
        unmatched += not chosen
        for i in chosen:
            found[i].append((len(chosen), bool(overlapping)))
    matches = []
    for reached in found:
        if not reached:
            matches.append("unlabelled")
        elif any(size > 1 for size, _ in reached):
            matches.append("ambiguous")
        else:
            matches.append("exact" if any(exact for _, exact in reached) else "tolerance")
    refused = sum(1 for i in within_tolerance if not found[i])
    return matches, unmatched, refused


@pytest.mark.parametrize("seed", range(20))
def test_same_results_as_the_naive_version(seed):
    """Few addresses, ports and seconds, so that tuples are reused and intervals touch often."""
    random = np.random.default_rng(seed)

    def endpoints():
        return {
            "src": str(random.choice([ATTACKER, VICTIM])),
            "sport": int(random.integers(0, 3)),
            "dst": str(random.choice([ATTACKER, VICTIM])),
            "dport": int(random.integers(0, 3)),
            "protocol": int(random.choice([6, 17])),
        }

    flows, rows = [], []
    for _ in range(150):
        first = int(random.integers(0, 60)) * 500
        flows.append(flow(first, first + int(random.integers(0, 6)) * 500, **endpoints()))
    for _ in range(60):
        first = int(random.integers(0, 30)) * 1000
        rows.append(row(first, first + int(random.integers(0, 3)) * 1000, **endpoints()))
    rows += rows[:5]

    result = labelling(flows, rows)
    matches, unmatched, refused = naive_labelling(flows, rows)
    expect(result, matches)
    assert len(result.unmatched_rows) == unmatched
    assert result.counts["neighbour_flows_refused"] == refused


def test_a_million_flows_in_under_30_seconds():
    random = np.random.default_rng(config.RANDOM_SEED)
    size, row_count = 1_000_000, 8000
    addresses = np.array([f"175.45.176.{i}" for i in range(4)] + [f"149.171.126.{i}" for i in range(20)])
    first = START + random.integers(0, 50_000_000, size)
    flows = pd.DataFrame(
        {
            "src_ip": addresses[random.integers(0, 4, size)],
            "src_port": random.integers(1024, 65536, size),
            "dst_ip": addresses[random.integers(4, len(addresses), size)],
            "dst_port": random.choice([22, 80, 443], size),
            "protocol": 6,
            "bidirectional_first_seen_ms": first,
            "bidirectional_last_seen_ms": first + random.integers(0, 2000, size),
        }
    )
    # Each row describes one of the flows, with its times cut to the second
    rows = flows.iloc[random.choice(size, row_count, replace=False)].copy()
    rows["first_timestamp_ms"] = rows.pop("bidirectional_first_seen_ms") // 1000 * 1000
    rows["last_timestamp_ms"] = rows.pop("bidirectional_last_seen_ms") // 1000 * 1000
    rows["label"] = 1

    started = time.monotonic()
    result = label.label_flows(flows, rows)
    assert time.monotonic() - started < 30
    assert result.counts["rows_matched"] == row_count
    assert result.counts["attack_flows"] >= row_count


@pytest.mark.skipif(os.environ.get("FLOWCLASS_REQUIRE_DATA") != "1", reason="FLOWCLASS_REQUIRE_DATA is not set to 1")
@pytest.mark.parametrize("max_mb", [20, 100])
def test_real_sample_of_trace_1(tmp_path, capsys, max_mb):
    """Extract the start of trace 1, label it and check that nearly all of its rows are found."""
    extract.run(config.DATASET_ZIP, tmp_path, [1], max_mb=max_mb)
    capsys.readouterr()
    counts = label.run(config.DATASET_ZIP, tmp_path, [1], max_mb=max_mb).counts
    with zipfile.ZipFile(config.DATASET_ZIP) as archive:
        assert counts["ground_truth_rows"] == len(label.parse_ground_truth(extract.read_ground_truth(archive)))
    assert counts["duplicate_rows_dropped"] == 8
    assert counts["ground_truth_rows"] == 7931
    assert counts["rows_counted"] > 0
    assert counts["match_rate"] >= 0.9
    categories = counts["exact_flows"] + counts["tolerance_flows"] + counts["ambiguous_flows"]
    assert categories == counts["attack_flows"] > 0
    if max_mb == 100:
        # One more attack overlaps the sample but ends beyond the last packet.
        assert counts["rows_matched"] == counts["rows_counted"] == 63
        assert counts["rows_matched_outside_coverage"] == 1
        assert counts["exact_flows"] == 64
        assert counts["tolerance_flows"] == counts["ambiguous_flows"] == 0
