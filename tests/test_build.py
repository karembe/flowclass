"""Check the build on small synthetic archives with the real NFStream, then on the real cached data."""

import json
import os
import shutil
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from flowclass import build, config, dataset, extract, fan, label, splits
from flowclass.build import BuildError
from tests.pcap_writer import Packet, write_classic_pcap

ATTACKER = "175.45.176.1"
SERVER = "10.0.0.9"
SAMPLE_MB = 1
SERVICES = ((80, "tcp"), (22, "tcp"), (53, "udp"))


def make_packets(start: float, first_port: int) -> list[Packet]:
    """Sixty short flows of three packets: HTTP, SSH and DNS in turn, one in four from the attacker."""
    packets = []
    for index in range(60):
        port, protocol = SERVICES[index % 3]
        source = ATTACKER if index % 4 == 0 else f"10.0.1.{index}"
        for step in range(3):
            moment = start + index + step / 10
            packets.append(Packet(moment, source, SERVER, first_port + index, port, protocol, 5 * step))
    return packets


def truth_row(packets: list[Packet], index: int, shift: int = 0) -> str:
    """Ground truth line of one flow, possibly moved in time by a number of seconds."""
    packet = packets[3 * index]
    first = int(packet.timestamp + shift) * 1000
    protocol = {"tcp": 6, "udp": 17}[packet.proto]
    return f"{first},{first + 1000},{packet.src},{packet.sport},{packet.dst},{packet.dport},{protocol}"


@pytest.fixture(scope="module")
def archive(tmp_path_factory) -> Path:
    """Traces 1 and 2, and trace 3 identical to trace 2. Two ground truth rows match nothing."""
    folder = tmp_path_factory.mktemp("archive")
    one, two = make_packets(1000, 20_000), make_packets(2000, 30_000)
    rows = [truth_row(packets, index) for packets in (one, two) for index in range(0, 40, 4)]
    rows += [truth_row(one, 0, shift=30), truth_row(one, 1).replace("10.0.1.1,", "10.0.7.7,")]
    header = ",".join(label.ROW_COLUMNS)
    path = folder / "data.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as output:
        for number, packets in ((1, one), (2, two), (3, two)):
            output.write(write_classic_pcap(folder / "capture", packets), f"trace_a_{number}.pcap")
        output.writestr("../flows/TRAIN.gt", "\n".join([header, *rows]) + "\n")
    return path


@pytest.fixture(scope="module")
def built(archive, tmp_path_factory) -> tuple[Path, Path]:
    """Cache folder and audit of a full build. Read only: see the copy fixture."""
    folder = tmp_path_factory.mktemp("built")
    build.run(archive, folder / "cache", folder / "results" / "dataset_audit.json")
    return folder / "cache", folder / "results" / "dataset_audit.json"


@pytest.fixture
def copy(built, tmp_path) -> tuple[Path, Path]:
    """Private copy of the full build, that a test may damage."""
    shutil.copytree(built[0].parent, tmp_path / "copy")
    return tmp_path / "copy" / "cache", tmp_path / "copy" / "results" / "dataset_audit.json"


def snapshot(folder: Path) -> dict[str, tuple[int, bytes]]:
    """Time and content of every file, except the lock and the samples."""
    return {
        str(path.relative_to(folder)): (path.stat().st_mtime_ns, path.read_bytes())
        for path in folder.rglob("*")
        if path.is_file() and path.name != "extract.lock" and "samples" not in path.relative_to(folder).parts
    }


def check_tables(cache: Path, audit: dict) -> None:
    """Every guarantee of a finished full build. Used on synthetic and on real data."""
    manifests = [extract.read_sealed_manifest(cache / f"{name}.parquet") for name in build.TABLES]
    assert {manifest["build_id"] for manifest in manifests} == {audit["build_id"]}

    columns = [
        "flow_id", "trace", "label", "match", "scope", "application", "group_id", "bidirectional_packets",
        "refused_neighbour", "unlabelled_attacker", *label.FLOW_TIMES,
    ]
    flows = pd.read_parquet(cache / "flows.parquet", columns=columns)
    rows = pd.read_parquet(cache / "splits.parquet")
    fans = pd.read_parquet(cache / "fan_views.parquet")
    totals, truth, cutoff = audit["totals"], audit["ground_truth"], audit["cutoff"]

    # Totals, trace by trace and overall
    assert len(flows) == len(rows) == len(fans) == totals["flows"]
    per_trace = {record["trace"]: record for record in audit["per_trace"]}
    assert len(per_trace) == audit["traces"]["processed"]
    assert flows["trace"].value_counts().to_dict() == {n: r["flows"] for n, r in per_trace.items() if r["flows"]}
    packets = flows.groupby("trace")["bidirectional_packets"].sum()
    for number, record in per_trace.items():
        assert record["packets_unexplained"] == 0
        assert sum(record["packets_by_category"].values()) == record["packets"]
        assert packets.get(number, 0) == record["packets_in_flows"] == record["packets_expected_in_flows"]
    assert totals["packets_unexplained"] == 0
    assert totals["packets_in_flows"] == flows["bidirectional_packets"].sum()
    assert flows["label"].sum() == truth["attack_flows"]
    matches = flows["match"].value_counts()
    for name in (label.EXACT, label.TOLERANCE, label.AMBIGUOUS):
        assert matches.get(name, 0) == truth[f"{name}_flows"]
    assert flows["refused_neighbour"].sum() == truth["neighbour_flows_refused"]
    sides = flows["unlabelled_attacker"].value_counts()
    for side in (label.BEFORE_LAST_TIME, label.AFTER_LAST_TIME):
        assert sides.get(side, 0) == truth[f"unlabelled_attacker_flows_{side}"]
    assert truth["rows_matched"] + truth["rows_unmatched_inside_coverage"] == truth["rows_counted"]
    reasons = truth["unmatched_reasons"].values()
    assert sum(sum(reason.values()) for reason in reasons) == truth["rows_unmatched"]
    start, end = (flows[name] for name in label.FLOW_TIMES)
    limit = cutoff["last_annotation_ms"]
    assert ((flows["scope"] == "covered") == (start <= limit)).all()
    assert cutoff["covered_flows"] == (start <= limit).sum()
    assert cutoff["flows_across_the_cutoff"] == ((start <= limit) & (end > limit)).sum()

    # The same unique ids everywhere, and no connection on two sides
    assert flows["flow_id"].is_unique
    for table in (rows, fans):
        np.testing.assert_array_equal(table["flow_id"], flows["flow_id"])
    for name in ("group_id", "label", "application", "scope"):
        assert (rows[name].astype(str) == flows[name].astype(str)).all()
    assert rows.groupby("group_id")["fold"].nunique().max() == 1
    assert set(rows["fold"]) == {0, 1, 2, 3, 4, 5}

    # The audit of the parts, and the pooled model as the union of all the applications
    split = splits.split_from_rows(rows)
    applications = audit["applications"]
    assert set(applications) == {*dataset.APPLICATIONS, dataset.POOLED}
    for application, report in applications.items():
        chosen = rows if application == dataset.POOLED else rows[rows["application"] == application]
        largest = chosen["group_id"].value_counts().max() if len(chosen) else 0
        assert report["largest_group_flows"] == largest
        for scope in build.AUDITED_SCOPES:
            selected = chosen if scope == dataset.FULL else chosen[chosen["scope"] == scope]
            parts = report[scope]["parts"]
            assert parts["all"]["attacks"] + parts["all"]["benign"] == len(selected)
            for name, fold in build.PARTS.items():
                training, evaluation = split.partition(application, scope, fold)
                part = parts[name]
                assert part["attacks"] + part["benign"] == len(evaluation) == (selected["fold"] == fold).sum()
                assert part["attacks"] == selected.loc[selected["fold"] == fold, "label"].sum()
                assert part["evaluation_has_both_classes"] == (0 < part["attacks"] < len(evaluation))
                classes = selected.loc[selected["flow_id"].isin(training), "label"].nunique()
                assert part["training_has_both_classes"] == (classes == 2)
    for scope in build.AUDITED_SCOPES:
        for part, side in ((part, side) for part in ("test", "train") for side in (0, 1)):
            members = [split.partition(name, scope)[1 - side] for name in dataset.APPLICATIONS]
            pooled = split.partition(dataset.POOLED, scope)[1 - side]
            np.testing.assert_array_equal(np.sort(np.concatenate(members)), np.sort(pooled), err_msg=part)
    whole = applications[dataset.POOLED][dataset.FULL]["parts"]["all"]
    assert whole["attacks"] + whole["benign"] == totals["flows"]
    assert whole["groups"] == rows["group_id"].nunique()

    # Outer test rows have no fan value in the fold views
    test_rows = rows["fold"] == splits.HOLDOUT
    for view in fan.VIEWS:
        missing = fans.filter(regex=f"^view_{view}_").isna()
        assert missing.shape[1] == len(dataset.FAN_FEATURES)
        assert (missing.all(axis=1) == (test_rows & (view != splits.HOLDOUT))).all()
        assert (missing.any(axis=1) == missing.all(axis=1)).all()


def test_full_build_is_consistent_and_complete(built):
    cache, audit_path = built
    audit = json.loads(audit_path.read_text())
    check_tables(cache, audit)
    assert audit["traces"] == {"processed": 2, "skipped": [{"trace": 3, "identical_to": 2}], "sample_mb": None}
    assert audit["totals"]["flows"] == 120 and audit["totals"]["packets"] == 360
    truth = audit["ground_truth"]
    assert (truth["rows_counted"], truth["rows_matched"], truth["attack_flows"]) == (22, 20, 20)
    assert truth["unmatched_reasons"]["inside_packet_times"] == {build.OTHER_TIME: 1, build.NEVER_SEEN: 1}
    # Fifteen attacker flows per trace, ten of them listed
    sides = (label.BEFORE_LAST_TIME, label.AFTER_LAST_TIME)
    unlabelled = [truth[f"unlabelled_attacker_flows_{side}"] for side in sides]
    assert unlabelled == [5, 5]
    # The last annotation ends 37 seconds after the start of trace 2: flows 0 to 37 begin before
    assert audit["cutoff"]["later_flows"] == 22
    assert audit["resources"]["traces_extracted"] == 2
    assert list((cache / "tmp").iterdir()) == []


def test_the_loader_gives_the_same_inputs_as_a_direct_computation(archive, built):
    loaded = build.open_build(archive, built[0])
    computed = fan.open_views(archive, built[0])
    pd.testing.assert_frame_equal(loaded.split.eligibility, computed.split.eligibility)
    for view in fan.VIEWS:
        for left, right in zip(loaded.load("HTTP", view=view), computed.load("HTTP", view=view)):
            np.testing.assert_array_equal(left.flow_id, right.flow_id)
            pd.testing.assert_frame_equal(left.features, right.features, check_dtype=False)
            np.testing.assert_array_equal(left.labels, right.labels)


def test_second_run_extracts_nothing_and_changes_nothing(archive, copy, monkeypatch):
    before = snapshot(copy[0].parent)
    monkeypatch.setattr(extract, "extract_trace", lambda *_: pytest.fail("a trace was extracted again"))
    audit = build.run(archive, *copy)
    assert audit["resources"]["traces_extracted"] == 0
    assert snapshot(copy[0].parent) == before


def test_forced_build_gives_the_same_id(archive, copy):
    before = json.loads(copy[1].read_text())
    audit = build.run(archive, *copy, force=True)
    assert audit["resources"]["traces_extracted"] == 2
    assert audit["build_id"] == before["build_id"]


def test_sample_build_leaves_the_full_results_unchanged(archive, copy):
    cache, audit_path = copy
    before = snapshot(cache.parent)
    sample = build.run(archive, cache, audit_path, numbers=[1], max_mb=SAMPLE_MB)
    assert snapshot(cache.parent) == before
    folder = extract.CachePaths(cache, SAMPLE_MB).flows
    assert json.loads((folder / audit_path.name).read_text())["build_id"] == sample["build_id"]
    assert sample["build_id"] != json.loads(audit_path.read_text())["build_id"]
    check_tables(folder, sample)
    # Only the rows inside the sample count: the rows of trace 2 were not read
    assert sample["ground_truth"]["rows_counted"] == 12
    assert len(build.open_build(archive, cache, [1], SAMPLE_MB).split.rows) == 60
    with pytest.raises(BuildError, match="other data or settings"):
        build.open_build(archive, cache, [2], SAMPLE_MB)


def test_a_selection_of_whole_traces_is_refused(archive, tmp_path):
    with pytest.raises(ValueError, match="sample"):
        build.run(archive, tmp_path / "cache", tmp_path / "audit.json", numbers=[1])
    with pytest.raises(SystemExit):
        build.main(["--traces", "1"])
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("name", build.TABLES)
def test_mixed_builds_are_refused(archive, copy, monkeypatch, name):
    cache, audit_path = copy
    old = (cache / f"{name}.parquet").read_bytes()
    # Same inputs, other content: only the build id can reveal the mix
    original = splits.make_split
    monkeypatch.setattr(splits, "make_split", lambda data: original(data, seed=7))
    build.run(archive, cache, audit_path)
    build.open_build(archive, cache)
    (cache / f"{name}.parquet").write_bytes(old)
    with pytest.raises(BuildError, match="different builds"):
        build.open_build(archive, cache)


def test_damaged_missing_or_outdated_tables_are_refused_then_rebuilt(archive, copy, monkeypatch):
    cache, audit_path = copy
    target = cache / "splits.parquet"
    content = bytearray(target.read_bytes())
    content[100] ^= 1
    target.write_bytes(content)
    with pytest.raises(BuildError, match="splits.parquet is missing or damaged"):
        build.open_build(archive, cache)
    target.unlink()
    with pytest.raises(BuildError, match="splits.parquet is missing or damaged"):
        build.open_build(archive, cache)
    build.run(archive, cache, audit_path)
    build.open_build(archive, cache)
    monkeypatch.setattr(config, "FAN_WINDOW_SECONDS", 30)
    with pytest.raises(BuildError, match="other data or settings"):
        build.open_build(archive, cache)


def test_a_crash_while_publishing_is_detected_and_repaired(archive, copy, monkeypatch):
    cache, audit_path = copy
    before = json.loads(audit_path.read_text())
    original, replace = splits.make_split, os.replace
    monkeypatch.setattr(splits, "make_split", lambda data: original(data, seed=7))

    def fail_on_splits(source, target):
        if Path(target).name == "splits.parquet":
            raise OSError("crash")
        replace(source, target)

    monkeypatch.setattr(os, "replace", fail_on_splits)
    with pytest.raises(OSError, match="crash"):
        build.run(archive, cache, audit_path)
    assert json.loads(audit_path.read_text()) == before
    assert not list((cache / "tmp").iterdir())
    with pytest.raises(BuildError, match="different builds"):
        build.open_build(archive, cache)
    monkeypatch.undo()
    assert build.run(archive, cache, audit_path)["build_id"] == before["build_id"]
    build.open_build(archive, cache)


def test_an_unexplained_packet_stops_the_build(archive, copy, monkeypatch):
    cache, audit_path = copy
    before = {name: value for name, value in snapshot(cache.parent).items() if "trace_" not in name}
    read_flows = extract.read_flows

    def lose_a_flow(capture):
        rows = read_flows(capture)
        next(rows)
        yield from rows

    monkeypatch.setattr(extract, "read_flows", lose_a_flow)
    with pytest.raises(BuildError, match="trace 1 has 3 unexplained packets"):
        build.run(archive, cache, audit_path, force=True)
    after = {name: value for name, value in snapshot(cache.parent).items() if "trace_" not in name}
    assert after == before


@pytest.mark.parametrize("limit", ["MEMORY_LIMIT_BYTES", "DISK_BUDGET_BYTES"])
def test_a_build_over_a_limit_is_not_published(monkeypatch, limit):
    peaks = {"peak_memory_bytes": 100, "peak_disk_bytes": 100}
    build._check_limits(peaks)
    monkeypatch.setattr(config, limit, 100)
    with pytest.raises(BuildError, match="the limit is 100"):
        build._check_limits(peaks)


def test_table_digest_sees_values_names_and_order():
    table = pd.DataFrame({"a": [1, 2], "b": ["x", "y"]})
    changed = [table.assign(b=["x", "z"]), table.rename(columns={"a": "c"}), table.iloc[::-1]]
    assert len({build.table_digest(version) for version in [table, *changed]}) == 4
    assert build.table_digest(table) == build.table_digest(table.copy())


@pytest.fixture(scope="module")
def real_audit() -> dict:
    """Committed audit. Without the private cache the test is skipped, unless the data is required."""
    if not config.DATASET_AUDIT.exists():
        pytest.skip("results/dataset_audit.json does not exist yet: run python -m flowclass.build")
    required = os.environ.get("FLOWCLASS_REQUIRE_DATA") == "1"
    missing = [name for name in build.TABLES if not (config.CACHE_DIR / f"{name}.parquet").exists()]
    if missing and not required:
        pytest.skip(f"cached tables absent ({', '.join(missing)}): run python -m flowclass.build")
    assert not missing, f"FLOWCLASS_REQUIRE_DATA=1 but {missing} are absent from {config.CACHE_DIR}"
    return json.loads(config.DATASET_AUDIT.read_text())


def test_real_build_matches_the_committed_audit(real_audit):
    check_tables(config.CACHE_DIR, real_audit)
    assert real_audit["traces"]["processed"] == 51
    assert real_audit["traces"]["skipped"] == [{"trace": 32, "identical_to": 21}, {"trace": 52, "identical_to": 21}]
    for application in ("HTTP", "SSH"):
        assert real_audit["applications"][application][dataset.FULL]["parts"]["all"]["benign"] > 0
    resources = real_audit["resources"]
    assert resources["traces_extracted"] == 51
    assert 0 < resources["peak_memory_bytes"] < 8e9
    assert 0 < resources["peak_disk_bytes"] < 25e9
    folders = (config.CACHE_DIR / "flows", config.CACHE_DIR / "tmp", config.CACHE_DIR / "samples")
    assert not [path for folder in folders for path in folder.rglob("*") if path.suffix in (".pcap", ".capture")]


def test_real_tables_belong_to_the_present_archive_and_settings(real_audit):
    if not config.DATASET_ZIP.exists() and os.environ.get("FLOWCLASS_REQUIRE_DATA") != "1":
        pytest.skip("DATASET.zip is absent: the build cannot be compared with it")
    inputs = build.describe_inputs(config.DATASET_ZIP, None, None)
    assert build.valid_build_id(build.Place(config.CACHE_DIR, None), inputs) == real_audit["build_id"]
