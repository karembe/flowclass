"""We extract the flows with NFStream, one capture at a time."""

import argparse
import fcntl
import hashlib
import io
import json
import os
import re
import shutil
import signal
import sys
import time
import zipfile
from collections import Counter
from collections.abc import Generator, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from importlib.metadata import version
from multiprocessing.context import ForkContext
from pathlib import Path, PurePosixPath

import pyarrow as pa
import pyarrow.parquet as pq
from nfstream import NFStreamer

from flowclass import config
from flowclass.packets import CaptureError, CaptureSummary, summarize_capture

TRACE_NAME = re.compile(r"trace_a_(\d+)\.pcap")
GROUND_TRUTH_NAME = "TRAIN.gt"
MANIFEST_KEY = b"flowclass_manifest"
CHECKSUM_KEY = b"flowclass_sha256"
EMPTY_CHECKSUM = b"0" * 64
COPY_CHUNK_BYTES = 4 * 1024**2
MEGABYTE = 1_000_000

# Space we keep free for the temporary files
PARQUET_SHARE = 0.10
PARQUET_FIXED_BYTES = 16 * 1024**2

# NFStream options, we don't decode the tunnels
NFSTREAM_SETTINGS = {
    "idle_timeout": config.IDLE_TIMEOUT,
    "active_timeout": config.ACTIVE_TIMEOUT,
    "statistical_analysis": True,
    "decode_tunnels": False,
    "accounting_mode": 0,
    "n_dissections": 20,
    "n_meters": config.NFSTREAM_WORKERS,
}

DIRECTIONS = ("bidirectional", "src2dst", "dst2src")
TCP_FLAGS = ("syn", "cwr", "ece", "urg", "ack", "psh", "rst", "fin")


def _nfstream_fields() -> list[pa.Field]:
    """Columns we keep from NFStream, with their types."""
    fields = [
        ("src_ip", pa.string()),
        ("src_port", pa.uint16()),
        ("dst_ip", pa.string()),
        ("dst_port", pa.uint16()),
        ("protocol", pa.uint8()),
        ("ip_version", pa.uint8()),
        ("vlan_id", pa.uint16()),
        ("expiration_id", pa.int8()),
    ]
    for direction in DIRECTIONS:
        fields += [
            (f"{direction}_first_seen_ms", pa.int64()),
            (f"{direction}_last_seen_ms", pa.int64()),
            (f"{direction}_duration_ms", pa.uint32()),
            (f"{direction}_packets", pa.uint32()),
            (f"{direction}_bytes", pa.uint64()),
        ]
        # ps is the packet size, piat_ms the time between two packets
        for measure in ("ps", "piat_ms"):
            fields += [
                (f"{direction}_min_{measure}", pa.uint32()),
                (f"{direction}_mean_{measure}", pa.float32()),
                (f"{direction}_stddev_{measure}", pa.float32()),
                (f"{direction}_max_{measure}", pa.uint32()),
            ]
        fields += [(f"{direction}_{flag}_packets", pa.uint32()) for flag in TCP_FLAGS]
    fields += [
        ("application_name", pa.string()),
        ("application_category_name", pa.string()),
        ("application_is_guessed", pa.uint8()),
        ("application_confidence", pa.uint8()),
    ]
    return [pa.field(name, kind, nullable=False) for name, kind in fields]


NFSTREAM_SCHEMA = pa.schema(_nfstream_fields())
RAW_SCHEMA = pa.schema([pa.field("identity", pa.uint64(), nullable=False), *NFSTREAM_SCHEMA])
FLOW_SCHEMA = pa.schema(
    [
        pa.field("flow_id", pa.uint64(), nullable=False),
        pa.field("trace", pa.uint16(), nullable=False),
        *NFSTREAM_SCHEMA,
    ]
)

IDENTITY_COLUMNS = ("src_ip", "src_port", "dst_ip", "dst_port", "protocol", "bidirectional_first_seen_ms")
# Order used when two flows look the same
TIE_FIRST_COLUMNS = ("bidirectional_last_seen_ms", "bidirectional_packets", "bidirectional_bytes")
TIE_COLUMNS = TIE_FIRST_COLUMNS + tuple(name for name in NFSTREAM_SCHEMA.names if name not in TIE_FIRST_COLUMNS)


class BudgetError(RuntimeError):
    """The cache would take too much space."""


class FlowFilesError(RuntimeError):
    """Some flow files can't be used."""


class BudgetedFile(io.BufferedWriter):
    """A file that stops writing when the disk limit is reached."""

    def __init__(self, path: Path, cache_root: Path):
        super().__init__(io.FileIO(path, "w"))
        self._room = config.DISK_BUDGET_BYTES - folder_size(cache_root)

    def write(self, data) -> int:
        size = memoryview(data).nbytes
        if size > self._room:
            raise BudgetError(f"{size} more bytes would put the cache over the disk budget")
        self._room -= size
        return super().write(data)


@dataclass(frozen=True)
class Trace:
    """One capture of the zip."""

    number: int
    member: zipfile.ZipInfo
    duplicate_of: int | None = None


@dataclass(frozen=True)
class CachePaths:
    """Folders where we save the files."""

    root: Path
    sample_mb: int | None = None

    @property
    def temporary(self) -> Path:
        return self.root / "tmp"

    @property
    def flows(self) -> Path:
        if self.sample_mb is None:
            return self.root / "flows"
        return self.root / "samples" / f"{self.sample_mb}mb"

    def parquet(self, number: int) -> Path:
        return self.flows / f"trace_{number:02d}.parquet"


def list_traces(archive: zipfile.ZipFile) -> list[Trace]:
    """List the captures and find the copies."""
    members: dict[int, zipfile.ZipInfo] = {}
    for member in archive.infolist():
        match = TRACE_NAME.fullmatch(PurePosixPath(member.filename).name)
        if match is None:
            continue
        number = int(match.group(1))
        if number in members:
            raise ValueError(f"trace {number} appears twice in the archive")
        members[number] = member
    if not members:
        raise ValueError("no capture found in the archive")
    first_seen: dict[tuple[int, int], int] = {}
    traces = []
    for number, member in sorted(members.items()):
        original = first_seen.setdefault((member.CRC, member.file_size), number)
        traces.append(Trace(number, member, None if original == number else original))
    return traces


def select_traces(traces: list[Trace], numbers: list[int] | None) -> list[Trace]:
    """Keep only the captures we asked for."""
    if numbers is None:
        return traces
    unknown = set(numbers) - {trace.number for trace in traces}
    if unknown:
        raise ValueError(f"traces not found in the archive: {sorted(unknown)}")
    return [trace for trace in traces if trace.number in numbers]


def build_request(trace: Trace, max_mb: int | None) -> dict:
    """Settings used for this capture, to know if we can reuse its file."""
    return {
        "member": trace.member.filename,
        "crc": trace.member.CRC,
        "size": trace.member.file_size,
        "nfstream_version": version("nfstream"),
        "settings": NFSTREAM_SETTINGS,
        "sample_limit_bytes": None if max_mb is None else max_mb * MEGABYTE,
        "schema_version": config.FLOW_SCHEMA_VERSION,
    }


def _covers_whole_capture(size: int, limit: int | None) -> bool:
    return limit is None or limit >= size


def _checksum_without(content: bytes, stored: bytes) -> bytes:
    before, _, after = content.rpartition(stored)
    return hashlib.sha256(before + after).hexdigest().encode()


def seal_file(path: Path) -> None:
    """Add a checksum to a finished file."""
    content = path.read_bytes()
    with open(path, "r+b") as output:
        output.seek(content.rindex(EMPTY_CHECKSUM))
        output.write(_checksum_without(content, EMPTY_CHECKSUM))


def read_sealed_manifest(path: Path) -> dict | None:
    """Read the information of a file, or None if it is damaged."""
    try:
        content = path.read_bytes()
        metadata = pq.read_metadata(pa.BufferReader(content))
        stored = metadata.metadata[CHECKSUM_KEY]
        if stored != _checksum_without(content, stored):
            return None
        manifest = json.loads(metadata.metadata[MANIFEST_KEY])
        return manifest if manifest["row_count"] == metadata.num_rows else None
    except (OSError, pa.ArrowException, KeyError, TypeError, ValueError):
        return None


def read_manifest(path: Path) -> dict | None:
    """Read the information of a finished capture, or None if we can't use it."""
    manifest = read_sealed_manifest(path)
    if manifest is None:
        return None
    try:
        cut = manifest["incomplete_tail_bytes"] != 0
        return None if cut and _covers_whole_capture(manifest["size"], manifest["sample_limit_bytes"]) else manifest
    except (KeyError, TypeError):
        return None


def packet_time_range(path: Path) -> tuple[int, int] | None:
    """First and last packet times of a capture."""
    manifest = json.loads(pq.read_schema(path).metadata[MANIFEST_KEY])
    first, last = manifest["first_packet_ms"], manifest["last_packet_ms"]
    return None if first is None else (first, last)


def is_current(manifest: dict | None, request: dict) -> bool:
    return manifest is not None and all(manifest.get(key) == value for key, value in request.items())


def current_manifest(trace: Trace, paths: CachePaths, max_mb: int | None) -> dict | None:
    manifest = read_manifest(paths.parquet(trace.number))
    return manifest if is_current(manifest, build_request(trace, max_mb)) else None


def folder_size(folder: Path) -> int:
    return sum(path.stat().st_size for path in folder.rglob("*") if path.is_file())


def check_budget(cache_root: Path, capture_bytes: int) -> None:
    """We check the free space before unpacking."""
    needed = capture_bytes + int(capture_bytes * PARQUET_SHARE) + PARQUET_FIXED_BYTES
    used = folder_size(cache_root)
    if used + needed > config.DISK_BUDGET_BYTES:
        raise BudgetError(f"cache uses {used} bytes and needs {needed} more: over the disk budget")
    free = shutil.disk_usage(cache_root).free
    if needed > free:
        raise BudgetError(f"{needed} bytes needed but only {free} free on the disk")


def _bytes_to_unpack(trace: Trace, limit: int | None) -> int:
    return trace.member.file_size if limit is None else min(limit, trace.member.file_size)


def unpack_capture(archive: zipfile.ZipFile, trace: Trace, target: Path, limit: int | None) -> None:
    """Unpack one capture, or only its beginning."""
    remaining = _bytes_to_unpack(trace, limit)
    with archive.open(trace.member) as source, open(target, "wb") as output:
        while remaining > 0:
            chunk = source.read(min(COPY_CHUNK_BYTES, remaining))
            if not chunk:
                raise EOFError(f"{trace.member.filename} is shorter than announced")
            output.write(chunk)
            remaining -= len(chunk)
        if limit is None:
            # Reading to the end also checks the file
            source.read(1)


class _WorkerContext(ForkContext):
    """We keep the list of the processes started by NFStream."""

    def __init__(self):
        super().__init__()
        self.workers = []

    def Process(self, *args, **kwargs):  # noqa: N802 (name imposed by multiprocessing)
        worker = super().Process(*args, **kwargs)
        self.workers.append(worker)
        return worker


def read_flows(capture: Path, workers: int = config.NFSTREAM_WORKERS) -> Iterator[tuple]:
    """Run NFStream and return the flows one by one."""
    # NFStream limits us to two cores, so we restore them at the end
    affinity = os.sched_getaffinity(0)
    context = _WorkerContext()
    try:
        streamer = NFStreamer(source=str(capture), **NFSTREAM_SETTINGS | {"n_meters": workers})
        if streamer.n_meters != workers:
            raise RuntimeError(
                f"{workers} NFStream workers need {workers + 1} CPU cores; "
                "lower FLOWCLASS_NFSTREAM_WORKERS"
            )
        # NFStream has no public option for this
        streamer._mp_context = context
        for flow in streamer:
            yield tuple(getattr(flow, name) for name in NFSTREAM_SCHEMA.names)
    finally:
        # We stop only the NFStream workers
        for worker in context.workers:
            if worker.is_alive():
                worker.terminate()
                worker.join()
        os.sched_setaffinity(0, affinity)


def _hash_64_bits(*parts) -> int:
    text = "|".join(str(part) for part in parts)
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "big")


def _table(rows: list[tuple], schema: pa.Schema) -> pa.Table:
    arrays = [pa.array(column, field.type) for column, field in zip(zip(*rows), schema)]
    return pa.Table.from_arrays(arrays, schema=schema)


def write_raw_flows(rows: Iterable[tuple], trace_number: int, output: io.BufferedIOBase) -> tuple[Counter, int]:
    """Write the flows to disk in small groups."""
    positions = [NFSTREAM_SCHEMA.names.index(name) for name in IDENTITY_COLUMNS]
    packets_position = NFSTREAM_SCHEMA.names.index("bidirectional_packets")
    identities: Counter = Counter()
    packets = 0
    batch = []
    with pq.ParquetWriter(output, RAW_SCHEMA, compression="zstd") as writer:
        for row in rows:
            identity = _hash_64_bits(trace_number, *(row[position] for position in positions))
            identities[identity] += 1
            packets += row[packets_position]
            batch.append((identity, *row))
            if len(batch) >= config.FLOW_BATCH_ROWS:
                writer.write_table(_table(batch, RAW_SCHEMA))
                batch = []
        if batch:
            writer.write_table(_table(batch, RAW_SCHEMA))
    return identities, packets


def rank_ties(raw_path: Path, identities: Counter) -> dict[int, int]:
    """Give a stable order to flows that look the same."""
    tied = {identity for identity, count in identities.items() if count > 1}
    if not tied:
        return {}
    candidates = []
    position = 0
    with pq.ParquetFile(raw_path) as raw:
        for batch in raw.iter_batches(config.FLOW_BATCH_ROWS):
            for index, identity in enumerate(batch.column("identity").to_pylist()):
                if identity in tied:
                    row = batch.slice(index, 1).to_pylist()[0]
                    content = tuple(row[name] for name in TIE_COLUMNS)
                    candidates.append((identity, content, position + index))
            position += batch.num_rows
    ranks: dict[int, int] = {}
    already_ranked: Counter = Counter()
    for identity, _, row_position in sorted(candidates):
        ranks[row_position] = already_ranked[identity]
        already_ranked[identity] += 1
    return ranks


def write_final_flows(
    raw_path: Path, output: io.BufferedIOBase, trace_number: int, ranks: dict[int, int], manifest: dict
) -> None:
    """Write the final file with the flow ids."""
    schema = FLOW_SCHEMA.with_metadata(
        {MANIFEST_KEY: json.dumps(manifest).encode(), CHECKSUM_KEY: EMPTY_CHECKSUM}
    )
    position = 0
    with pq.ParquetFile(raw_path) as raw, pq.ParquetWriter(output, schema, compression="zstd") as writer:
        for batch in raw.iter_batches(config.FLOW_BATCH_ROWS):
            flow_ids = [
                _hash_64_bits(identity, ranks.get(position + index, 0))
                for index, identity in enumerate(batch.column("identity").to_pylist())
            ]
            columns = [
                pa.array(flow_ids, pa.uint64()),
                pa.array([trace_number] * batch.num_rows, pa.uint16()),
                *batch.columns[1:],
            ]
            writer.write_batch(pa.RecordBatch.from_arrays(columns, schema=schema))
            position += batch.num_rows


def build_manifest(request: dict, summary: CaptureSummary, dropped: int, flow_packets: int, rows: int) -> dict:
    return {
        **request,
        "packets": {
            "total": summary.total,
            "categories": summary.counts,
            "expected_in_flows": summary.expected_in_flows,
            "in_flows": flow_packets,
            "unexplained": summary.expected_in_flows - flow_packets,
        },
        "incomplete_tail_bytes": dropped,
        "first_packet_ms": summary.first_ms,
        "last_packet_ms": summary.last_ms,
        "row_count": rows,
    }


def extract_trace(archive: zipfile.ZipFile, trace: Trace, paths: CachePaths, request: dict) -> dict:
    """Extract the flows of one capture."""
    limit = request["sample_limit_bytes"]
    unpacked_size = _bytes_to_unpack(trace, limit)
    check_budget(paths.root, unpacked_size)
    capture = paths.temporary / f"trace_{trace.number:02d}.capture"
    raw = paths.temporary / f"trace_{trace.number:02d}.raw.parquet"
    final = paths.temporary / f"trace_{trace.number:02d}.final.parquet"
    try:
        unpack_capture(archive, trace, capture, limit)
        summary = summarize_capture(capture)
        dropped = capture.stat().st_size - summary.complete_size
        # Only a sample can be cut in the middle of a packet
        if dropped and _covers_whole_capture(trace.member.file_size, limit):
            raise CaptureError(f"{trace.member.filename} ends with an incomplete record of {dropped} bytes")
        # We cut the last incomplete packet, or NFStream never stops
        os.truncate(capture, summary.complete_size)
        rows = read_flows(capture)
        try:
            with BudgetedFile(raw, paths.root) as output:
                identities, flow_packets = write_raw_flows(rows, trace.number, output)
        finally:
            # We stop the workers even after an error
            if isinstance(rows, Generator):
                rows.close()
        # We don't need the capture anymore
        capture.unlink()
        manifest = build_manifest(request, summary, dropped, flow_packets, identities.total())
        ranks = rank_ties(raw, identities)
        with BudgetedFile(final, paths.root) as output:
            write_final_flows(raw, output, trace.number, ranks, manifest)
        seal_file(final)
        # We replace the old file only when the new one is complete
        os.replace(final, paths.parquet(trace.number))
        return manifest
    finally:
        for path in (capture, raw, final):
            path.unlink(missing_ok=True)


def read_ground_truth(archive: zipfile.ZipFile) -> bytes:
    """Read TRAIN.gt from the zip."""
    members = [m for m in archive.infolist() if PurePosixPath(m.filename).name == GROUND_TRUTH_NAME]
    if len(members) != 1:
        raise ValueError(f"expected one {GROUND_TRUTH_NAME} in the archive, found {len(members)}")
    return archive.read(members[0])


def copy_ground_truth(archive: zipfile.ZipFile, paths: CachePaths) -> None:
    content = read_ground_truth(archive)
    target = paths.root / GROUND_TRUTH_NAME
    if target.exists() and target.read_bytes() == content:
        return
    temporary = paths.temporary / GROUND_TRUTH_NAME
    with BudgetedFile(temporary, paths.root) as output:
        output.write(content)
    os.replace(temporary, target)


def ignored_files(traces: list[Trace], paths: CachePaths, max_mb: int | None) -> list[str]:
    """Old files that we don't use."""
    current = {
        paths.parquet(trace.number)
        for trace in traces
        if trace.duplicate_of is None and current_manifest(trace, paths, max_mb) is not None
    }
    return sorted(path.name for path in paths.flows.glob("trace_*.parquet") if path not in current)


def current_flow_files(
    archive_path: Path, cache_root: Path, max_mb: int | None = None, numbers: list[int] | None = None
) -> dict[int, Path]:
    """Return the valid flow file of each capture."""
    paths = CachePaths(cache_root, max_mb)
    with zipfile.ZipFile(archive_path) as archive:
        traces = select_traces(list_traces(archive), numbers)
    files, problems = {}, []
    for trace in traces:
        if trace.duplicate_of is not None:
            continue
        path = paths.parquet(trace.number)
        if current_manifest(trace, paths, max_mb) is not None:
            files[trace.number] = path
        elif not path.exists():
            problems.append(f"trace {trace.number} is missing")
        elif read_manifest(path) is None:
            problems.append(f"trace {trace.number} is damaged")
        else:
            problems.append(f"trace {trace.number} is outdated")
    if problems:
        raise FlowFilesError(f"{', '.join(problems)}: run python -m flowclass.extract with the same options")
    return files


@contextmanager
def exclusive_cache(paths: CachePaths) -> Iterator[None]:
    """Only one run at a time, and we clean the old temporary files."""
    paths.temporary.mkdir(parents=True, exist_ok=True)
    paths.flows.mkdir(parents=True, exist_ok=True)
    with open(paths.root / "extract.lock", "w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("another extraction is already using this cache folder") from None
        for stale in paths.temporary.iterdir():
            stale.unlink()
        yield


def run(
    archive_path: Path,
    cache_root: Path,
    numbers: list[int] | None = None,
    max_mb: int | None = None,
    force: bool = False,
) -> list[int]:
    """Extract all the captures we asked for."""
    paths = CachePaths(cache_root, max_mb)
    rebuilt = []
    with zipfile.ZipFile(archive_path) as archive:
        all_traces = list_traces(archive)
        traces = select_traces(all_traces, numbers)
        with exclusive_cache(paths):
            copy_ground_truth(archive, paths)
            ignored = ignored_files(all_traces, paths, max_mb)
            if ignored:
                print("ignored, not valid for this archive and these settings:", ", ".join(ignored), flush=True)
            for index, trace in enumerate(traces, start=1):
                label = f"[{index}/{len(traces)}] trace {trace.number}:"
                if trace.duplicate_of is not None:
                    print(label, f"skipped, identical to trace {trace.duplicate_of}", flush=True)
                    continue
                manifest = current_manifest(trace, paths, max_mb)
                if not force and manifest is not None:
                    print(label, f"reused, {manifest['row_count']} flows", flush=True)
                    continue
                started = time.monotonic()
                manifest = extract_trace(archive, trace, paths, build_request(trace, max_mb))
                rebuilt.append(trace.number)
                packets = manifest["packets"]
                print(
                    label,
                    f"{manifest['row_count']} flows, {packets['total']} packets,",
                    f"{packets['unexplained']} unexplained, {time.monotonic() - started:.0f} s",
                    flush=True,
                )
    return rebuilt


def stop_cleanly_on_signals() -> None:
    """We clean the temporary files even after Ctrl-C."""
    main_process = os.getpid()

    def stop(signal_number, _frame):
        if os.getpid() != main_process:
            os._exit(1)
        sys.exit(128 + signal_number)

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)


def trace_numbers(text: str) -> list[int]:
    return [int(part) for part in text.split(",")]


def positive_int(text: str) -> int:
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return value


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m flowclass.extract", description=__doc__.splitlines()[0])
    parser.add_argument("--traces", type=trace_numbers, help="trace numbers separated by commas (default: all)")
    parser.add_argument("--max-mb", type=positive_int, help="use only the first megabytes of each trace")
    parser.add_argument("--force", action="store_true", help="rebuild even if the cached result is current")
    options = parser.parse_args(arguments)
    stop_cleanly_on_signals()
    run(config.DATASET_ZIP, config.CACHE_DIR, options.traces, options.max_mb, options.force)


if __name__ == "__main__":
    main()
