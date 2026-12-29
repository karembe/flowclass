"""Extract the flows of DATASET.zip with NFStream, one capture at a time.

Run with:  python -m flowclass.extract [--traces 1,6] [--max-mb 100] [--force]

For each trace: unpack one pcap, check its packets, run NFStream, publish one compressed
parquet file, then delete the pcap. The archive is only read. A finished trace is reused
when its manifest (stored inside the parquet file) still matches the request. No finished file is
ever deleted: only a complete new version replaces it. Later steps get their files from
current_flow_files, which returns only the valid ones.
The order of the rows is not guaranteed: sort by flow_id to get a reproducible order.
"""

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
# SHA-256 of the whole parquet file, stored in its own footer; see seal_file
CHECKSUM_KEY = b"flowclass_sha256"
EMPTY_CHECKSUM = b"0" * 64
COPY_CHUNK_BYTES = 4 * 1024**2
MEGABYTE = 1_000_000

# Room kept for the two temporary parquet files, as a share of the capture plus a fixed part.
# Real files are near 1 % of the capture. A capture made of tiny flows could need more, so this
# estimate only refuses early: BudgetedFile enforces the limit while the files are written.
PARQUET_SHARE = 0.10
PARQUET_FIXED_BYTES = 16 * 1024**2

# Everything that changes the flows. Tunnels are not decoded: the ground truth lists the
# outer addresses, and a random UDP port could be mistaken for a tunnel.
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
    """List the NFStream columns kept, each with the smallest safe type.

    MAC addresses and free texts (user agent, server name...) are left out: they are not
    used as features and would only make the cache larger.
    """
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
# The raw file also holds the hash of the flow identity, needed to find ties
RAW_SCHEMA = pa.schema([pa.field("identity", pa.uint64(), nullable=False), *NFSTREAM_SCHEMA])
FLOW_SCHEMA = pa.schema(
    [
        pa.field("flow_id", pa.uint64(), nullable=False),
        pa.field("trace", pa.uint16(), nullable=False),
        *NFSTREAM_SCHEMA,
    ]
)

IDENTITY_COLUMNS = ("src_ip", "src_port", "dst_ip", "dst_port", "protocol", "bidirectional_first_seen_ms")
# Order used between flows with the same identity: end, packets, bytes, then all other columns
TIE_FIRST_COLUMNS = ("bidirectional_last_seen_ms", "bidirectional_packets", "bidirectional_bytes")
TIE_COLUMNS = TIE_FIRST_COLUMNS + tuple(name for name in NFSTREAM_SCHEMA.names if name not in TIE_FIRST_COLUMNS)


class BudgetError(RuntimeError):
    """The cache would use too much disk space."""


class FlowFilesError(RuntimeError):
    """Some finished flow files cannot be used."""


class BudgetedFile(io.BufferedWriter):
    """New file that refuses any write that would push the cache folder over the disk budget.

    Only one budgeted file may be open at a time, and nothing else may grow meanwhile.
    """

    def __init__(self, path: Path, cache_root: Path):
        super().__init__(io.FileIO(path, "w"))
        self._room = config.DISK_BUDGET_BYTES - folder_size(cache_root)

    def write(self, data) -> int:
        """Write the data completely, or refuse it before anything reaches the disk."""
        size = memoryview(data).nbytes
        if size > self._room:
            raise BudgetError(f"{size} more bytes would put the cache over the disk budget")
        self._room -= size
        return super().write(data)


@dataclass(frozen=True)
class Trace:
    """One capture of the archive; duplicate_of is the number of an identical earlier trace."""

    number: int
    member: zipfile.ZipInfo
    duplicate_of: int | None = None


@dataclass(frozen=True)
class CachePaths:
    """Places used in the cache folder. Samples never share a folder with full results."""

    root: Path
    sample_mb: int | None = None

    @property
    def temporary(self) -> Path:
        """Folder of unfinished files, emptied at every start."""
        return self.root / "tmp"

    @property
    def flows(self) -> Path:
        """Folder of finished parquet files."""
        if self.sample_mb is None:
            return self.root / "flows"
        return self.root / "samples" / f"{self.sample_mb}mb"

    def parquet(self, number: int) -> Path:
        """Finished file of one trace."""
        return self.flows / f"trace_{number:02d}.parquet"


def list_traces(archive: zipfile.ZipFile) -> list[Trace]:
    """List the captures by number and mark those with the CRC and size of an earlier one."""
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
    """Keep the requested traces, or all of them; an unknown number is an error."""
    if numbers is None:
        return traces
    unknown = set(numbers) - {trace.number for trace in traces}
    if unknown:
        raise ValueError(f"traces not found in the archive: {sorted(unknown)}")
    return [trace for trace in traces if trace.number in numbers]


def build_request(trace: Trace, max_mb: int | None) -> dict:
    """Describe everything the result depends on; a cached file must match all of it."""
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
    """Tell whether the sample limit, if any, leaves the capture uncut."""
    return limit is None or limit >= size


def _checksum_without(content: bytes, stored: bytes) -> bytes:
    """Hash a file content, leaving out the checksum written inside it."""
    before, _, after = content.rpartition(stored)
    return hashlib.sha256(before + after).hexdigest().encode()


def seal_file(path: Path) -> None:
    """Write the checksum of a complete file over its empty checksum, without changing its size."""
    content = path.read_bytes()
    with open(path, "r+b") as output:
        output.seek(content.rindex(EMPTY_CHECKSUM))
        output.write(_checksum_without(content, EMPTY_CHECKSUM))


def read_sealed_manifest(path: Path) -> dict | None:
    """Return the manifest of any file closed by seal_file, or None if it is missing or damaged.

    The whole file is read, because an intact footer says nothing about the rows before it.
    """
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
    """Return the manifest of a valid finished trace, or None if it is missing or unusable.

    A whole capture with an incomplete tail was damaged: results built from it are not valid.
    """
    manifest = read_sealed_manifest(path)
    if manifest is None:
        return None
    try:
        cut = manifest["incomplete_tail_bytes"] != 0
        return None if cut and _covers_whole_capture(manifest["size"], manifest["sample_limit_bytes"]) else manifest
    except (KeyError, TypeError):
        return None


def packet_time_range(path: Path) -> tuple[int, int] | None:
    """Give the time range of the packets, rounded inwards, of a file returned by current_flow_files."""
    manifest = json.loads(pq.read_schema(path).metadata[MANIFEST_KEY])
    first, last = manifest["first_packet_ms"], manifest["last_packet_ms"]
    return None if first is None else (first, last)


def is_current(manifest: dict | None, request: dict) -> bool:
    """Tell whether a cached manifest answers this exact request."""
    return manifest is not None and all(manifest.get(key) == value for key, value in request.items())


def current_manifest(trace: Trace, paths: CachePaths, max_mb: int | None) -> dict | None:
    """Return the manifest of a trace if its file can be used: the only rule for reuse and reading."""
    manifest = read_manifest(paths.parquet(trace.number))
    return manifest if is_current(manifest, build_request(trace, max_mb)) else None


def folder_size(folder: Path) -> int:
    """Total size in bytes of the files of a folder."""
    return sum(path.stat().st_size for path in folder.rglob("*") if path.is_file())


def check_budget(cache_root: Path, capture_bytes: int) -> None:
    """Refuse to unpack when the cache or the disk would be too full.

    The current cache size already contains the old version of the file being replaced.
    """
    needed = capture_bytes + int(capture_bytes * PARQUET_SHARE) + PARQUET_FIXED_BYTES
    used = folder_size(cache_root)
    if used + needed > config.DISK_BUDGET_BYTES:
        raise BudgetError(f"cache uses {used} bytes and needs {needed} more: over the disk budget")
    free = shutil.disk_usage(cache_root).free
    if needed > free:
        raise BudgetError(f"{needed} bytes needed but only {free} free on the disk")


def _bytes_to_unpack(trace: Trace, limit: int | None) -> int:
    """Size of the part of the capture that is used: all of it, or the sample limit."""
    return trace.member.file_size if limit is None else min(limit, trace.member.file_size)


def unpack_capture(archive: zipfile.ZipFile, trace: Trace, target: Path, limit: int | None) -> None:
    """Copy one capture, or only its first bytes, to a path chosen by us, never by the archive."""
    remaining = _bytes_to_unpack(trace, limit)
    with archive.open(trace.member) as source, open(target, "wb") as output:
        while remaining > 0:
            chunk = source.read(min(COPY_CHUNK_BYTES, remaining))
            if not chunk:
                raise EOFError(f"{trace.member.filename} is shorter than announced")
            output.write(chunk)
            remaining -= len(chunk)
        if limit is None:
            # Reading up to the end makes zipfile verify the CRC
            source.read(1)


class _WorkerContext(ForkContext):
    """Process factory given to NFStream, to know exactly which processes it started."""

    def __init__(self):
        super().__init__()
        self.workers = []

    def Process(self, *args, **kwargs):  # noqa: N802 (name imposed by multiprocessing)
        """Create a process and remember it."""
        worker = super().Process(*args, **kwargs)
        self.workers.append(worker)
        return worker


def read_flows(capture: Path) -> Iterator[tuple]:
    """Run NFStream on a capture and yield one tuple per flow, in NFSTREAM_SCHEMA order."""
    # NFStream pins this process to two cores: restore the original cores afterwards,
    # otherwise the next trace would silently run with a single worker.
    affinity = os.sched_getaffinity(0)
    context = _WorkerContext()
    try:
        streamer = NFStreamer(source=str(capture), **NFSTREAM_SETTINGS)
        if streamer.n_meters != config.NFSTREAM_WORKERS:
            raise RuntimeError(
                f"{config.NFSTREAM_WORKERS} NFStream workers need {config.NFSTREAM_WORKERS + 1} CPU cores; "
                "lower NFSTREAM_WORKERS in flowclass/config.py"
            )
        # NFStream has no public option for this; its version is pinned
        streamer._mp_context = context
        for flow in streamer:
            yield tuple(getattr(flow, name) for name in NFSTREAM_SCHEMA.names)
    finally:
        # After an error, the workers would keep the deleted capture open. Only NFStream's own
        # workers are stopped: the caller may have other child processes.
        for worker in context.workers:
            if worker.is_alive():
                worker.terminate()
                worker.join()
        os.sched_setaffinity(0, affinity)


def _hash_64_bits(*parts) -> int:
    """Hash values into a 64-bit number that is the same on every machine."""
    text = "|".join(str(part) for part in parts)
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "big")


def _table(rows: list[tuple], schema: pa.Schema) -> pa.Table:
    """Turn a list of rows into an Arrow table; a value that does not fit its type fails."""
    arrays = [pa.array(column, field.type) for column, field in zip(zip(*rows), schema)]
    return pa.Table.from_arrays(arrays, schema=schema)


def write_raw_flows(rows: Iterable[tuple], trace_number: int, output: io.BufferedIOBase) -> tuple[Counter, int]:
    """Write the flows in bounded batches; return the count of each identity and the packets."""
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
    """Give a rank, by row position, to flows that share the same identity.

    The rank depends on the content of the flows, never on the order chosen by NFStream.
    """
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
    """Copy the raw flows, replacing the identity by the final id and adding the manifest."""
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
    """Complete the request with the measured results."""
    return {
        **request,
        "packets": {
            "total": summary.total,
            "categories": summary.counts,
            "expected_in_flows": summary.expected_in_flows,
            "in_flows": flow_packets,
            # Measured on both sides, so this shows any disagreement instead of hiding it
            "unexplained": summary.expected_in_flows - flow_packets,
        },
        "incomplete_tail_bytes": dropped,
        # Every packet counts, also those that make no flow: this is the time range really read, rounded inwards
        "first_packet_ms": summary.first_ms,
        "last_packet_ms": summary.last_ms,
        "row_count": rows,
    }


def extract_trace(archive: zipfile.ZipFile, trace: Trace, paths: CachePaths, request: dict) -> dict:
    """Build the parquet file of one trace and return its manifest."""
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
        # Only a sample may stop inside a packet; a whole capture that does is damaged
        if dropped and _covers_whole_capture(trace.member.file_size, limit):
            raise CaptureError(f"{trace.member.filename} ends with an incomplete record of {dropped} bytes")
        # Cut an incomplete last record: NFStream would loop forever on it
        os.truncate(capture, summary.complete_size)
        rows = read_flows(capture)
        try:
            with BudgetedFile(raw, paths.root) as output:
                identities, flow_packets = write_raw_flows(rows, trace.number, output)
        finally:
            # Stop the NFStream workers now, even if the writing failed before the last flow
            if isinstance(rows, Generator):
                rows.close()
        # The capture is no longer needed: leave its room to the final file
        capture.unlink()
        manifest = build_manifest(request, summary, dropped, flow_packets, identities.total())
        ranks = rank_ties(raw, identities)
        with BudgetedFile(final, paths.root) as output:
            write_final_flows(raw, output, trace.number, ranks, manifest)
        seal_file(final)
        # One rename publishes the flows and their manifest together
        os.replace(final, paths.parquet(trace.number))
        return manifest
    finally:
        for path in (capture, raw, final):
            path.unlink(missing_ok=True)


def read_ground_truth(archive: zipfile.ZipFile) -> bytes:
    """Read TRAIN.gt from the archive; its archive path "../flows" is ignored.

    Reading it here makes zipfile verify the CRC of the stored content.
    """
    members = [m for m in archive.infolist() if PurePosixPath(m.filename).name == GROUND_TRUTH_NAME]
    if len(members) != 1:
        raise ValueError(f"expected one {GROUND_TRUTH_NAME} in the archive, found {len(members)}")
    return archive.read(members[0])


def copy_ground_truth(archive: zipfile.ZipFile, paths: CachePaths) -> None:
    """Copy the content of TRAIN.gt into the cache."""
    content = read_ground_truth(archive)
    target = paths.root / GROUND_TRUTH_NAME
    if target.exists() and target.read_bytes() == content:
        return
    temporary = paths.temporary / GROUND_TRUTH_NAME
    with BudgetedFile(temporary, paths.root) as output:
        output.write(content)
    os.replace(temporary, target)


def ignored_files(traces: list[Trace], paths: CachePaths, max_mb: int | None) -> list[str]:
    """Name the finished files that do not answer a trace of this archive; they are left untouched."""
    current = {
        paths.parquet(trace.number)
        for trace in traces
        if trace.duplicate_of is None and current_manifest(trace, paths, max_mb) is not None
    }
    return sorted(path.name for path in paths.flows.glob("trace_*.parquet") if path not in current)


def current_flow_files(
    archive_path: Path, cache_root: Path, max_mb: int | None = None, numbers: list[int] | None = None
) -> dict[int, Path]:
    """Return the finished parquet file of each trace, by trace number, without changing the disk.

    Every later step must get its files here and never list the flows folder: that folder may
    still hold files of duplicates, of removed traces or of older settings. Duplicates are left
    out. An error names each trace whose file is missing, outdated or damaged.
    """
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
    """Create the folders, allow a single run at a time and remove files left by a crash."""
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
    """Extract the requested traces and return the numbers of those really rebuilt."""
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
    """Turn Ctrl-C and termination into a normal exit, so that temporary files are deleted.

    NFStream swallows KeyboardInterrupt and would let a partial result look complete.
    """
    main_process = os.getpid()

    def stop(signal_number, _frame):
        # The workers inherit this handler and must stop at once
        if os.getpid() != main_process:
            os._exit(1)
        sys.exit(128 + signal_number)

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)


def trace_numbers(text: str) -> list[int]:
    """Read a list such as "1,6"."""
    return [int(part) for part in text.split(",")]


def positive_int(text: str) -> int:
    """Read a number greater than zero."""
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("must be greater than zero")
    return value


def main(arguments: list[str] | None = None) -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(prog="python -m flowclass.extract", description=__doc__.splitlines()[0])
    parser.add_argument("--traces", type=trace_numbers, help="trace numbers separated by commas (default: all)")
    parser.add_argument("--max-mb", type=positive_int, help="use only the first megabytes of each trace")
    parser.add_argument("--force", action="store_true", help="rebuild even if the cached result is current")
    options = parser.parse_args(arguments)
    stop_cleanly_on_signals()
    run(config.DATASET_ZIP, config.CACHE_DIR, options.traces, options.max_mb, options.force)


if __name__ == "__main__":
    main()
