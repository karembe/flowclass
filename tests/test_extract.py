"""Check the extraction on small synthetic archives, with the real NFStream."""

import json
import multiprocessing
import os
import random
import threading
import time
import zipfile
import zlib
from pathlib import Path

import pyarrow.parquet as pq
import pytest

from flowclass import config, extract
from flowclass.packets import CaptureError
from tests.pcap_writer import KNOWN_PACKETS, Packet, write_classic_pcap, write_pcapng

OTHER_PACKETS = [Packet(5.0 + i, "10.0.0.7", "10.0.0.8", 5000, 53, "udp", 10 + i) for i in range(4)]
GROUND_TRUTH = b"first_timestamp_ms,last_timestamp_ms\n1,2\n"
CLASSIC_KNOWN = "trace_a_1.pcap"


def build_archive(path: Path, captures: dict[str, bytes]) -> Path:
    """Write an archive with the ground truth stored outside its root, as in the real one."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in captures.items():
            archive.writestr(name, content)
        archive.writestr("../flows/TRAIN.gt", GROUND_TRUTH)
    return path


@pytest.fixture
def captures(tmp_path) -> dict[str, bytes]:
    """Traces 1, 2 and 10; trace 10 is identical to trace 2 and stored before it."""
    known = write_classic_pcap(tmp_path / "a", KNOWN_PACKETS).read_bytes()
    other = write_pcapng(tmp_path / "b", OTHER_PACKETS).read_bytes()
    return {"trace_a_10.pcap": other, CLASSIC_KNOWN: known, "trace_a_2.pcap": other}


@pytest.fixture
def archive(tmp_path, captures) -> Path:
    """Synthetic archive in its own folder, so that any path escape is visible."""
    folder = tmp_path / "input"
    folder.mkdir()
    return build_archive(folder / "data.zip", captures)


@pytest.fixture
def cache(tmp_path) -> Path:
    """Cache folder, not created yet."""
    return tmp_path / "work" / "cache"


def snapshot(folder: Path) -> dict[str, bytes]:
    """Content of every file under a folder."""
    return {str(path.relative_to(folder)): path.read_bytes() for path in folder.rglob("*") if path.is_file()}


def flow_file(cache: Path, number: int) -> Path:
    """Path of a finished full trace."""
    return cache / "flows" / f"trace_{number:02d}.parquet"


def assert_no_temporary(cache: Path) -> None:
    """No unpacked capture or partial parquet is left."""
    assert list((cache / "tmp").iterdir()) == []


def test_duplicates_are_skipped_and_nothing_escapes(archive, cache, tmp_path):
    """The lowest number of identical captures is kept and only the cache is written."""
    before = snapshot(tmp_path)
    assert extract.run(archive, cache) == [1, 2]
    after = snapshot(tmp_path)
    assert {name: after[name] for name in before} == before
    assert {name.removeprefix("work/cache/") for name in after.keys() - before.keys()} == {
        "TRAIN.gt",
        "extract.lock",
        "flows/trace_01.parquet",
        "flows/trace_02.parquet",
    }
    assert (cache / "TRAIN.gt").read_bytes() == GROUND_TRUTH
    assert_no_temporary(cache)


def test_flows_and_manifest_are_complete(archive, cache):
    """The parquet file holds the statistics and a manifest with the measured packets."""
    extract.run(archive, cache, [1])
    table = pq.read_table(flow_file(cache, 1))
    assert table.num_rows == 2
    assert {"bidirectional_mean_ps", "src2dst_stddev_piat_ms", "application_name"} <= set(table.column_names)
    assert len(set(table["flow_id"].to_pylist())) == 2
    manifest = extract.read_manifest(flow_file(cache, 1))
    assert manifest["member"] == CLASSIC_KNOWN
    assert manifest["settings"]["idle_timeout"] == 60 and manifest["settings"]["active_timeout"] == 120
    assert manifest["settings"]["statistical_analysis"] is True
    assert manifest["row_count"] == 2
    packets = manifest["packets"]
    assert (packets["total"], packets["in_flows"], packets["unexplained"]) == (5, 5, 0)


def test_disagreement_is_reported_as_unexplained(archive, cache, monkeypatch):
    """A flow lost by NFStream appears in the manifest instead of being hidden."""
    real = extract.read_flows
    monkeypatch.setattr(extract, "read_flows", lambda path: sorted(real(path))[1:])
    extract.run(archive, cache, [1])
    packets = extract.read_manifest(flow_file(cache, 1))["packets"]
    assert packets["unexplained"] == packets["expected_in_flows"] - packets["in_flows"] > 0


def test_identical_rerun_does_no_work(archive, cache, monkeypatch):
    """The second run neither unpacks a capture nor touches a file."""
    extract.run(archive, cache)
    times = {path: path.stat().st_mtime_ns for path in cache.rglob("*.parquet")}

    def fail(*_):
        raise AssertionError("a current trace was unpacked again")

    monkeypatch.setattr(extract, "unpack_capture", fail)
    assert extract.run(archive, cache) == []
    assert {path: path.stat().st_mtime_ns for path in cache.rglob("*.parquet")} == times


def test_changed_crc_rebuilds_only_that_trace(archive, cache, captures, tmp_path):
    """New content of the same size changes the CRC, so the trace is built again."""
    extract.run(archive, cache)
    changed = bytearray(captures[CLASSIC_KNOWN])
    changed[-1] ^= 1
    build_archive(archive, {**captures, CLASSIC_KNOWN: bytes(changed)})
    assert extract.run(archive, cache) == [1]


def test_changed_setting_version_or_damage_rebuilds(archive, cache, monkeypatch):
    """A new setting, schema version or NFStream version, or a damaged file, forces a rebuild."""
    extract.run(archive, cache, [1])
    monkeypatch.setitem(extract.NFSTREAM_SETTINGS, "active_timeout", 100)
    assert extract.run(archive, cache, [1]) == [1]
    monkeypatch.setattr(config, "FLOW_SCHEMA_VERSION", config.FLOW_SCHEMA_VERSION + 1)
    assert extract.run(archive, cache, [1]) == [1]
    monkeypatch.setattr(extract, "version", lambda _: "0.0.0")
    assert extract.run(archive, cache, [1]) == [1]
    flow_file(cache, 1).write_bytes(b"damaged")
    assert extract.run(archive, cache, [1]) == [1]
    assert extract.run(archive, cache, [1]) == []


def test_ids_do_not_depend_on_nfstream_order(archive, cache, monkeypatch):
    """Shuffled output gives the same ids, even for two flows with the same key and start."""
    names = extract.NFSTREAM_SCHEMA.names
    real = extract.read_flows
    seed = 0

    def shuffled_with_ties(path):
        rows = sorted(real(path))
        # The twins differ only in the very last column, the hardest case to order
        twin = list(rows[0])
        twin[names.index("application_confidence")] += 1
        rows.append(tuple(twin))
        random.Random(seed).shuffle(rows)
        return iter(rows)

    monkeypatch.setattr(extract, "read_flows", shuffled_with_ties)
    # Two rows per batch: tied flows also land in different batches
    monkeypatch.setattr(config, "FLOW_BATCH_ROWS", 2)
    orders, contents = set(), []
    for seed in range(6):
        assert extract.run(archive, cache, [1], force=True) == [1]
        rows = pq.read_table(flow_file(cache, 1)).to_pylist()
        orders.add(tuple(row["flow_id"] for row in rows))
        contents.append({row["flow_id"]: row for row in rows})
    assert len(orders) > 1
    assert len(contents[0]) == 3
    assert all(content == contents[0] for content in contents)


@pytest.mark.parametrize("has_old_file", [True, False])
@pytest.mark.parametrize("moment", ["writing", "renaming"])
def test_failure_keeps_a_valid_state(archive, cache, monkeypatch, has_old_file, moment):
    """After a failure the old file is intact or absent, and the next run recovers."""
    if has_old_file:
        extract.run(archive, cache, [1])
    else:
        extract.run(archive, cache, [2])
    before = snapshot(cache)
    with monkeypatch.context() as patch:
        if moment == "writing":
            real = extract.read_flows

            def broken(path):
                yield next(real(path))
                raise OSError("injected failure")

            patch.setattr(extract, "read_flows", broken)
        else:
            real_replace = os.replace

            def broken_replace(source, target):
                if str(target).endswith(".parquet"):
                    raise OSError("injected failure")
                real_replace(source, target)

            patch.setattr(extract.os, "replace", broken_replace)
        with pytest.raises(OSError, match="injected failure"):
            extract.run(archive, cache, [1], force=True)
    assert snapshot(cache) == before
    assert flow_file(cache, 1).exists() == has_old_file
    assert_no_temporary(cache)
    assert extract.run(archive, cache, [1]) == ([] if has_old_file else [1])
    assert extract.read_manifest(flow_file(cache, 1))["row_count"] == 2


@pytest.mark.parametrize("has_old_file", [True, False])
@pytest.mark.parametrize("failing_batch", [2, 4])
def test_failure_after_a_written_batch_keeps_a_valid_state(archive, cache, monkeypatch, has_old_file, failing_batch):
    """The failure comes after real parquet writes: batches 1-2 are the raw file, 3-4 the final one."""
    extract.run(archive, cache, [1 if has_old_file else 2])
    before = snapshot(cache)
    children = set(multiprocessing.active_children())
    real_write = pq.ParquetWriter.write_table
    written = []

    def write_then_fail(writer, table, *args, **kwargs):
        real_write(writer, table, *args, **kwargs)
        written.append(table.num_rows)
        if len(written) == failing_batch:
            raise OSError("injected failure")

    with monkeypatch.context() as patch:
        patch.setattr(config, "FLOW_BATCH_ROWS", 1)
        patch.setattr(pq.ParquetWriter, "write_table", write_then_fail)
        with pytest.raises(OSError, match="injected failure") as failure:
            extract.run(archive, cache, [1], force=True)
        # The error is still referenced here, yet no NFStream worker may survive
        assert failure.value and set(multiprocessing.active_children()) <= children
    assert written == [1] * failing_batch
    assert snapshot(cache) == before
    assert extract.run(archive, cache, [1], force=True) == [1]
    assert extract.read_manifest(flow_file(cache, 1))["row_count"] == 2


@pytest.mark.parametrize("change", ["duplicate", "removed"])
def test_file_of_a_dropped_trace_is_kept_but_never_returned(change, archive, cache, captures, capsys):
    """A trace that becomes a duplicate, or leaves the archive, keeps its file; readers do not get it."""
    extract.run(archive, cache)
    before = snapshot(cache)
    known = captures[CLASSIC_KNOWN]
    build_archive(archive, {CLASSIC_KNOWN: known} | ({"trace_a_2.pcap": known} if change == "duplicate" else {}))
    capsys.readouterr()
    assert extract.run(archive, cache) == []
    ignored = [line for line in capsys.readouterr().out.splitlines() if line.startswith("ignored")]
    assert len(ignored) == 1 and "trace_02.parquet" in ignored[0] and "trace_01" not in ignored[0]
    assert extract.current_flow_files(archive, cache) == {1: flow_file(cache, 1)}
    assert snapshot(cache) == before


def test_current_flow_files_returns_valid_files_only(archive, cache, monkeypatch):
    """Missing, outdated and damaged traces are named, and reading never changes the disk."""
    with pytest.raises(extract.FlowFilesError, match="trace 1 is missing, trace 2 is missing"):
        extract.current_flow_files(archive, cache)
    assert not cache.exists()
    extract.run(archive, cache)
    extract.run(archive, cache, [1], max_mb=1)
    before = snapshot(cache)
    assert extract.current_flow_files(archive, cache) == {1: flow_file(cache, 1), 2: flow_file(cache, 2)}
    assert extract.current_flow_files(archive, cache, numbers=[2, 10]) == {2: flow_file(cache, 2)}
    sample = cache / "samples" / "1mb" / "trace_01.parquet"
    assert extract.current_flow_files(archive, cache, max_mb=1, numbers=[1]) == {1: sample}
    with pytest.raises(extract.FlowFilesError, match="trace 2 is missing"):
        extract.current_flow_files(archive, cache, max_mb=1)
    with pytest.raises(ValueError, match="99"):
        extract.current_flow_files(archive, cache, numbers=[99])
    with monkeypatch.context() as patch:
        patch.setitem(extract.NFSTREAM_SETTINGS, "active_timeout", 100)
        with pytest.raises(extract.FlowFilesError, match="trace 1 is outdated, trace 2 is outdated"):
            extract.current_flow_files(archive, cache)
    assert snapshot(cache) == before
    flow_file(cache, 2).write_bytes(b"damaged")
    before = snapshot(cache)
    with pytest.raises(extract.FlowFilesError, match="^trace 2 is damaged:"):
        extract.current_flow_files(archive, cache)
    assert snapshot(cache) == before


def test_damaged_rows_under_an_intact_footer_are_rebuilt(archive, cache):
    """A file whose first column was zeroed is refused by readers and rebuilt, though its footer is fine."""
    extract.run(archive, cache, [1])
    result = flow_file(cache, 1)
    flow_ids = pq.read_table(result)["flow_id"].to_pylist()
    column = pq.read_metadata(result).row_group(0).column(0)
    start = column.data_page_offset
    if column.has_dictionary_page:
        start = min(start, column.dictionary_page_offset)
    content = bytearray(result.read_bytes())
    content[start : start + column.total_compressed_size] = bytes(column.total_compressed_size)
    result.write_bytes(content)
    assert pq.read_metadata(result).num_rows == len(flow_ids)
    with pytest.raises(extract.FlowFilesError, match="^trace 1 is damaged:"):
        extract.current_flow_files(archive, cache, numbers=[1])
    assert result.read_bytes() == content
    assert extract.run(archive, cache, [1]) == [1]
    assert sorted(pq.read_table(result)["flow_id"].to_pylist()) == sorted(flow_ids)
    assert extract.current_flow_files(archive, cache, numbers=[1]) == {1: result}


def test_any_changed_byte_is_detected(archive, cache):
    """One wrong bit anywhere, in the rows, the footer or the checksum itself, makes the file unusable."""
    extract.run(archive, cache, [1])
    result = flow_file(cache, 1)
    content = result.read_bytes()
    checksum = pq.read_metadata(result).metadata[extract.CHECKSUM_KEY]
    positions = [*range(0, len(content), 23), content.index(checksum), len(content) - 1]
    for position in positions:
        changed = bytearray(content)
        changed[position] ^= 1
        result.write_bytes(changed)
        assert extract.read_manifest(result) is None, f"byte {position}"
    result.write_bytes(content[:-1])
    assert extract.read_manifest(result) is None
    result.write_bytes(content)
    assert extract.read_manifest(result)["row_count"] == 2


@pytest.mark.skipif(os.geteuid() == 0, reason="root ignores file permissions")
def test_unreadable_file_survives_a_failed_rebuild(archive, cache, monkeypatch):
    """A file that cannot be read is not proven invalid: it stays until a new version is complete."""
    extract.run(archive, cache, [1])
    result = flow_file(cache, 1)
    content = result.read_bytes()
    result.chmod(0)
    with monkeypatch.context() as patch:
        patch.setattr(config, "DISK_BUDGET_BYTES", extract.folder_size(cache) + 1)
        with pytest.raises(extract.BudgetError):
            extract.run(archive, cache, [1], force=True)
    with pytest.raises(extract.FlowFilesError, match="trace 1"):
        extract.current_flow_files(archive, cache, numbers=[1])
    result.chmod(0o600)
    assert result.read_bytes() == content
    assert extract.run(archive, cache, [1]) == []


@pytest.mark.parametrize("write", [write_classic_pcap, write_pcapng])
@pytest.mark.parametrize("max_mb", [None, 1])
def test_incomplete_whole_capture_is_refused(write, max_mb, tmp_path, cache):
    """A capture cut in the archive itself is an error, also when the sample limit covers all of it."""
    content = write(tmp_path / "whole", KNOWN_PACKETS).read_bytes()[:-1]
    source = build_archive(tmp_path / "data.zip", {CLASSIC_KNOWN: content})
    with pytest.raises(CaptureError, match="incomplete"):
        extract.run(source, cache, max_mb=max_mb)
    assert list(cache.rglob("*.parquet")) == []
    assert_no_temporary(cache)


@pytest.mark.parametrize("problem", ["no ground truth", "no capture", "damaged ground truth", "damaged same truth"])
def test_unusable_archive_leaves_the_cache_untouched(problem, archive, cache, captures):
    """An archive that cannot be used is refused and every finished result is kept."""
    extract.run(archive, cache)
    before = snapshot(cache)
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_STORED) as target:
        if problem != "no capture":
            target.writestr(CLASSIC_KNOWN, captures[CLASSIC_KNOWN])
        if problem != "no ground truth":
            target.writestr("../flows/TRAIN.gt", GROUND_TRUTH + (b"" if problem == "damaged same truth" else b"3,4\n"))
    if problem == "damaged ground truth":
        archive.write_bytes(archive.read_bytes().replace(b"3,4\n", b"3,5\n"))
    if problem == "damaged same truth":
        # The announced CRC still equals the one of the cached copy: only reading shows the damage
        archive.write_bytes(archive.read_bytes().replace(b"1,2\n", b"1,3\n"))
    with pytest.raises((ValueError, zipfile.BadZipFile)):
        extract.run(archive, cache)
    assert snapshot(cache) == before


@pytest.mark.parametrize("max_mb", [None, 1])
@pytest.mark.parametrize("tail_is_recorded", [True, False])
def test_old_result_of_an_incomplete_capture_is_not_reused(max_mb, tail_is_recorded, tmp_path, cache):
    """A result that an earlier version built from a damaged whole capture is neither reused nor returned."""
    four = write_classic_pcap(tmp_path / "four", KNOWN_PACKETS[:4]).read_bytes()
    damaged = write_classic_pcap(tmp_path / "whole", KNOWN_PACKETS[:5]).read_bytes()[:-1]
    source = build_archive(tmp_path / "data.zip", {CLASSIC_KNOWN: four})
    extract.run(source, cache, max_mb=max_mb)
    result = extract.CachePaths(cache, max_mb).parquet(1)
    manifest = extract.read_manifest(result)
    manifest.update(crc=zlib.crc32(damaged), size=len(damaged), incomplete_tail_bytes=len(damaged) - len(four))
    if not tail_is_recorded:
        del manifest["incomplete_tail_bytes"]
    table = pq.read_table(result)
    metadata = {extract.MANIFEST_KEY: json.dumps(manifest), extract.CHECKSUM_KEY: extract.EMPTY_CHECKSUM}
    pq.write_table(table.replace_schema_metadata(metadata), result)
    # A valid checksum, so that only the incomplete tail can explain the refusal
    extract.seal_file(result)
    before = result.read_bytes()
    build_archive(source, {CLASSIC_KNOWN: damaged})
    with pytest.raises(CaptureError, match="incomplete"):
        extract.run(source, cache, max_mb=max_mb)
    with pytest.raises(extract.FlowFilesError, match="trace 1 is damaged"):
        extract.current_flow_files(source, cache, max_mb=max_mb)
    assert result.read_bytes() == before


def test_other_child_processes_survive(tmp_path):
    """Only the NFStream workers are stopped, not the children the caller started before or meanwhile."""
    capture = write_classic_pcap(tmp_path / "a", KNOWN_PACKETS)
    fork = multiprocessing.get_context("fork")
    children = [fork.Process(target=time.sleep, args=(60,)) for _ in range(2)]
    try:
        children[0].start()
        rows = extract.read_flows(capture)
        next(rows)
        children[1].start()
        rows.close()
        assert all(child.is_alive() for child in children)
        assert set(multiprocessing.active_children()) == set(children)
    finally:
        for child in children:
            if child.pid is not None:
                child.terminate()
                child.join()


def test_stale_temporary_files_are_removed(archive, cache):
    """Files left by a killed run disappear at the next start."""
    (cache / "tmp").mkdir(parents=True)
    (cache / "tmp" / "trace_09.capture").write_bytes(b"left over")
    extract.run(archive, cache, [1])
    assert_no_temporary(cache)


def test_workers_and_cores_are_restored(archive, cache):
    """NFStream pins the process to two cores; the extraction must undo it."""
    cores = os.sched_getaffinity(0)
    extract.run(archive, cache, [1])
    assert os.sched_getaffinity(0) == cores


def test_budget_refuses_an_oversized_unpack(archive, cache, monkeypatch):
    """Nothing is unpacked when the cache or the disk would be too full."""
    monkeypatch.setattr(extract, "PARQUET_FIXED_BYTES", 0)
    size = 1000
    cache.mkdir(parents=True)
    (cache / "old").write_bytes(b"x" * 500)
    needed = 500 + int(size * (1 + extract.PARQUET_SHARE))
    monkeypatch.setattr(config, "DISK_BUDGET_BYTES", needed)
    extract.check_budget(cache, size)
    monkeypatch.setattr(config, "DISK_BUDGET_BYTES", needed - 1)
    with pytest.raises(extract.BudgetError):
        extract.check_budget(cache, size)
    monkeypatch.setattr(config, "DISK_BUDGET_BYTES", 10)
    monkeypatch.setattr(extract, "unpack_capture", lambda *_: pytest.fail("unpacked over budget"))
    with pytest.raises(extract.BudgetError):
        extract.run(archive, cache, [1])


def test_budget_holds_while_writing(tmp_path, cache, monkeypatch):
    """Many tiny flows can beat the estimate: the run then stops before passing the budget."""
    packets = [Packet(i / 1000, "10.0.0.1", "10.0.0.2", 1000 + i, 53, "udp") for i in range(3000)]
    content = write_classic_pcap(tmp_path / "tiny", packets).read_bytes()
    source = build_archive(tmp_path / "data.zip", {CLASSIC_KNOWN: content})
    monkeypatch.setattr(extract, "PARQUET_FIXED_BYTES", 0)
    monkeypatch.setattr(config, "FLOW_BATCH_ROWS", 100)
    # Exactly what the check before unpacking accepts
    budget = int(len(content) * (1 + extract.PARQUET_SHARE)) + len(GROUND_TRUTH)
    monkeypatch.setattr(config, "DISK_BUDGET_BYTES", budget)
    peak, stop = 0, threading.Event()

    def watch():
        nonlocal peak
        while not stop.wait(0.001):
            try:
                peak = max(peak, extract.folder_size(cache))
            except FileNotFoundError:
                continue

    watcher = threading.Thread(target=watch)
    watcher.start()
    try:
        with pytest.raises(extract.BudgetError, match="more bytes"):
            extract.run(source, cache)
    finally:
        stop.set()
        watcher.join()
    assert len(content) < peak <= budget
    assert not flow_file(cache, 1).exists()
    assert_no_temporary(cache)
    monkeypatch.undo()
    assert extract.run(source, cache) == [1]
    assert extract.read_manifest(flow_file(cache, 1))["row_count"] == 3000


def test_full_disk_is_refused(cache, monkeypatch):
    """The free space of the disk is checked too."""
    cache.mkdir(parents=True)
    monkeypatch.setattr(extract.shutil, "disk_usage", lambda _: type("Usage", (), {"free": 100}))
    with pytest.raises(extract.BudgetError, match="free"):
        extract.check_budget(cache, 1000)


@pytest.mark.parametrize("write", [write_classic_pcap, write_pcapng])
def test_sample_stops_at_the_last_complete_packet(write, tmp_path, cache, monkeypatch):
    """A limit inside packet 4 gives flows made of exactly 3 packets, in a separate folder."""
    whole = write(tmp_path / "whole", KNOWN_PACKETS)
    three = write(tmp_path / "three", KNOWN_PACKETS[:3]).stat().st_size
    source = build_archive(tmp_path / "data.zip", {CLASSIC_KNOWN: whole.read_bytes()})
    monkeypatch.setattr(extract, "MEGABYTE", three + 21)
    extract.run(source, cache, max_mb=1)
    manifest = extract.read_manifest(cache / "samples" / "1mb" / "trace_01.parquet")
    assert manifest["packets"]["total"] == manifest["packets"]["in_flows"] == 3
    assert manifest["incomplete_tail_bytes"] == 21
    assert manifest["sample_limit_bytes"] == three + 21
    assert not flow_file(cache, 1).exists()


def test_corrupted_archive_is_refused(archive, cache):
    """A capture whose CRC is wrong is never published."""
    content = write_classic_pcap(archive.parent / "c", KNOWN_PACKETS).read_bytes()
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_STORED) as target:
        target.writestr(CLASSIC_KNOWN, content)
        target.writestr("../flows/TRAIN.gt", GROUND_TRUTH)
    data = bytearray(archive.read_bytes())
    data[data.index(content) + len(content) - 1] ^= 1
    archive.write_bytes(data)
    with pytest.raises(zipfile.BadZipFile):
        extract.run(archive, cache, [1])
    assert not flow_file(cache, 1).exists()
    assert_no_temporary(cache)


def test_unknown_trace_and_second_run_are_refused(archive, cache):
    """A wrong number and a parallel run on the same cache give clear errors."""
    with pytest.raises(ValueError, match="99"):
        extract.run(archive, cache, [99])
    paths = extract.CachePaths(cache)
    with extract._exclusive_cache(paths), pytest.raises(RuntimeError, match="already"):
        extract.run(archive, cache, [1])


@pytest.mark.skipif(not config.DATASET_ZIP.exists(), reason="DATASET.zip is not present")
def test_real_archive_duplicates():
    """In the real archive, 21, 32 and 52 are the only identical captures."""
    with zipfile.ZipFile(config.DATASET_ZIP) as real:
        traces = extract.list_traces(real)
    assert [trace.number for trace in traces] == list(range(1, 54))
    assert {t.number: t.duplicate_of for t in traces if t.duplicate_of} == {32: 21, 52: 21}
