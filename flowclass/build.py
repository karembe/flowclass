"""We build the full dataset with one command."""

import argparse
import hashlib
import json
import os
import zipfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from flowclass import config, dataset, extract, fan, label, splits
from flowclass.packets import CATEGORIES
from flowclass.resources import ResourceMonitor

FLOWS = "flows"
SPLITS = "splits"
FAN_VIEWS = "fan_views"
TABLES = (FLOWS, SPLITS, FAN_VIEWS)

LABEL_COLUMNS = ("label", "match", "refused_neighbour", "unlabelled_attacker")
# We use the annotated period for the main results, and all the flows once
AUDITED_SCOPES = ("covered", dataset.FULL)
PARTS = {"test": splits.HOLDOUT} | {f"fold_{fold}": fold for fold in splits.FOLDS}

OTHER_TIME = "same_addresses_and_ports_at_another_time"
NEVER_SEEN = "addresses_and_ports_never_seen"


class BuildError(RuntimeError):
    """The dataset can't be built or used."""


@dataclass(frozen=True)
class Place:
    """Folder where we save the tables."""

    cache_root: Path
    max_mb: int | None

    @property
    def folder(self) -> Path:
        if self.max_mb is None:
            return self.cache_root
        return extract.CachePaths(self.cache_root, self.max_mb).flows

    def table(self, name: str) -> Path:
        return self.folder / f"{name}.parquet"

    def audit(self, full_audit: Path) -> Path:
        return full_audit if self.max_mb is None else self.folder / full_audit.name


def _digest(value: dict) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def table_digest(table: pd.DataFrame) -> str:
    digest = hashlib.sha256("|".join(table.columns).encode())
    digest.update(pd.util.hash_pandas_object(table, index=False).to_numpy().tobytes())
    return digest.hexdigest()


def describe_inputs(archive_path: Path, numbers: list[int] | None, max_mb: int | None) -> dict:
    """Everything that can change the result."""
    with zipfile.ZipFile(archive_path) as archive:
        traces = extract.select_traces(extract.list_traces(archive), numbers)
        truth = extract.read_ground_truth(archive)
    return {
        "traces": {
            str(trace.number): extract.build_request(trace, max_mb) for trace in traces if trace.duplicate_of is None
        },
        "ground_truth_sha256": hashlib.sha256(truth).hexdigest(),
        "seed": config.RANDOM_SEED,
        "fan_window_seconds": config.FAN_WINDOW_SECONDS,
        "label_tolerance_ms": label.TOLERANCE_MS,
        "attacker_network": config.ATTACKER_NETWORK,
        "build_schema_version": config.BUILD_SCHEMA_VERSION,
    }


def _utc(milliseconds: int | None) -> str | None:
    if milliseconds is None:
        return None
    return datetime.fromtimestamp(milliseconds / 1000, UTC).isoformat(timespec="milliseconds")


def audit_traces(files: dict[int, Path], flows: pd.DataFrame) -> list[dict]:
    """Check that we lost no packet and no flow."""
    loaded = flows.groupby("trace")["bidirectional_packets"].agg(["size", "sum"])
    records, problems = [], []
    for number, path in files.items():
        manifest = extract.read_manifest(path)
        packets = manifest["packets"]
        rows, flow_packets = loaded.loc[number] if number in loaded.index else (0, 0)
        if packets["unexplained"] != 0:
            problems.append(f"trace {number} has {packets['unexplained']} unexplained packets")
        if (rows, flow_packets) != (manifest["row_count"], packets["in_flows"]):
            problems.append(f"trace {number} does not match its loaded flows")
        records.append(
            {
                "trace": number,
                "flows": int(rows),
                "packets": packets["total"],
                "packets_by_category": packets["categories"],
                "packets_expected_in_flows": packets["expected_in_flows"],
                "packets_in_flows": int(flow_packets),
                "packets_unexplained": packets["unexplained"],
                "first_packet_ms": manifest["first_packet_ms"],
                "last_packet_ms": manifest["last_packet_ms"],
                "first_packet_utc": _utc(manifest["first_packet_ms"]),
                "last_packet_utc": _utc(manifest["last_packet_ms"]),
            }
        )
    if problems:
        raise BuildError("; ".join(problems))
    return records


def sum_traces(records: list[dict]) -> dict:
    names = (
        "flows", "packets", "packets_expected_in_flows", "packets_in_flows", "packets_unexplained",
    )
    totals = {name: sum(record[name] for record in records) for name in names}
    totals["packets_by_category"] = {
        category: sum(record["packets_by_category"].get(category, 0) for record in records) for category in CATEGORIES
    }
    return totals


def explain_unmatched(flows: pd.DataFrame, unmatched: pd.DataFrame) -> dict:
    known = pd.MultiIndex.from_frame(label.join_keys(flows)).unique()
    seen = pd.MultiIndex.from_frame(label.join_keys(unmatched)).isin(known)
    inside = unmatched["inside_coverage"].to_numpy()
    return {
        place: {OTHER_TIME: int((rows & seen).sum()), NEVER_SEEN: int((rows & ~seen).sum())}
        for place, rows in (("inside_packet_times", inside), ("outside_packet_times", ~inside))
    }


def audit_ground_truth(
    flows: pd.DataFrame, truth: pd.DataFrame, labelling: label.Labelling, coverage: list[tuple[int, int]]
) -> dict:
    """Count the attacks we matched."""
    measured = label.label_flows(flows, truth, coverage)
    counts = {name: value for name, value in labelling.counts.items() if name != "flows"}
    return counts | {
        "rows_inside_packet_times": measured.counts["rows_counted"],
        "match_rate_inside_packet_times": measured.counts["match_rate"],
        "unmatched_reasons": explain_unmatched(flows, measured.unmatched_rows),
    }


def audit_cutoff(flows: pd.DataFrame, cutoff: int) -> dict:
    """Count the flows before and after the last known attack."""
    start, end = (flows[name] for name in label.FLOW_TIMES)
    return {
        "last_annotation_ms": cutoff,
        "last_annotation_utc": _utc(cutoff),
        "covered_flows": int((start <= cutoff).sum()),
        "later_flows": int((start > cutoff).sum()),
        "flows_across_the_cutoff": int(((start <= cutoff) & (end > cutoff)).sum()),
    }


def _count_part(rows: pd.DataFrame, base_flows: int, base_groups: int) -> dict:
    groups = rows["group_id"].nunique()
    attacks = int(rows["label"].sum())
    return {
        "attacks": attacks,
        "benign": len(rows) - attacks,
        "groups": groups,
        "attack_groups": rows.loc[rows["label"] == 1, "group_id"].nunique(),
        "flow_ratio": len(rows) / base_flows if base_flows else None,
        "group_ratio": groups / base_groups if base_groups else None,
    }


def audit_split(split: splits.Split) -> dict:
    """Count the attacks in each part of the split."""
    report = {}
    for application in (*dataset.APPLICATIONS, dataset.POOLED):
        chosen = split.rows
        if application != dataset.POOLED:
            chosen = chosen[chosen["application"] == application]
        report[application] = {
            "largest_group_flows": int(chosen["group_id"].value_counts().max()) if len(chosen) else 0
        }
        for scope in AUDITED_SCOPES:
            rows = chosen if scope == dataset.FULL else chosen[chosen["scope"] == scope]
            training = rows[rows["fold"] != splits.HOLDOUT]
            whole = len(rows), rows["group_id"].nunique()
            development = len(training), training["group_id"].nunique()
            parts = {"all": _count_part(rows, *whole), "train": _count_part(training, *whole)}
            for name, fold in PARTS.items():
                eligible = split.eligibility.loc[(application, scope, fold)]
                base = whole if fold == splits.HOLDOUT else development
                parts[name] = _count_part(rows[rows["fold"] == fold], *base) | {
                    "training_has_both_classes": bool(eligible["train_both"]),
                    "evaluation_has_both_classes": bool(eligible["eval_both"]),
                    "undefined_metrics": eligible["undefined_metrics"],
                }
            report[application][scope] = {
                "trainable_folds": [int(fold) for fold in eligible["trainable_folds"]],
                "out_of_fold_scores_possible": bool(eligible["oof_possible"]),
                "parts": parts,
            }
    return report


def _view_column(view: int, feature: str) -> str:
    return f"view_{view}_{feature}"


def _write_table(table: pd.DataFrame, target: Path, manifest: dict, cache_root: Path) -> None:
    content = pa.Table.from_pandas(table, preserve_index=False)
    metadata = {
        **(content.schema.metadata or {}),
        extract.MANIFEST_KEY: json.dumps(manifest | {"row_count": len(table)}).encode(),
        extract.CHECKSUM_KEY: extract.EMPTY_CHECKSUM,
    }
    content = content.replace_schema_metadata(metadata)
    with extract.BudgetedFile(target, cache_root) as output:
        pq.write_table(content, output, compression="zstd")
    extract.seal_file(target)


def valid_build_id(place: Place, inputs: dict) -> str:
    """Check that the three tables go together."""
    expected = _digest(inputs)
    ids = {}
    for name in TABLES:
        manifest = extract.read_sealed_manifest(place.table(name))
        if manifest is None:
            raise BuildError(f"{name}.parquet is missing or damaged: run python -m flowclass.build")
        if manifest.get("inputs_sha256") != expected:
            raise BuildError(f"{name}.parquet was built from other data or settings: run python -m flowclass.build")
        ids[name] = manifest["build_id"]
    if len(set(ids.values())) != 1:
        raise BuildError(f"tables of different builds: {ids}")
    return ids[FLOWS]


def publish(tables: dict[str, pd.DataFrame], place: Place, inputs: dict) -> str:
    """Save the three tables with the same id."""
    content = {name: table_digest(table) for name, table in tables.items()}
    inputs_sha256 = _digest(inputs)
    build_id = _digest({"inputs": inputs_sha256, "content": content})[:16]
    try:
        if valid_build_id(place, inputs) == build_id:
            return build_id
    except BuildError:
        pass
    manifest = {"build_id": build_id, "inputs_sha256": inputs_sha256}
    temporary = extract.CachePaths(place.cache_root, place.max_mb).temporary
    try:
        for name, table in tables.items():
            _write_table(table, temporary / f"{name}.parquet", manifest, place.cache_root)
        for name in tables:
            os.replace(temporary / f"{name}.parquet", place.table(name))
    finally:
        for name in tables:
            (temporary / f"{name}.parquet").unlink(missing_ok=True)
    return build_id


def _write_audit(audit: dict, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    try:
        temporary.write_text(json.dumps(audit, indent=1) + "\n")
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)


def _keeps_measures(old_path: Path, new: dict) -> bool:
    """We keep the memory and disk values of the full run."""
    try:
        old = json.loads(old_path.read_text())
        extracted = [audit["resources"]["traces_extracted"] for audit in (old, new)]
    except (OSError, ValueError, KeyError, TypeError):
        return False
    same = {**old, "resources": None} == {**json.loads(json.dumps(new)), "resources": None}
    return same and (extracted[0] > extracted[1] or not extracted[1])


def _check_limits(peaks: dict) -> None:
    """Stop if we used too much memory or disk."""
    for name, limit in (
        ("peak_memory_bytes", config.MEMORY_LIMIT_BYTES), ("peak_disk_bytes", config.DISK_BUDGET_BYTES),
    ):
        if peaks[name] >= limit:
            raise BuildError(f"{name} is {peaks[name]}, the limit is {limit}")


def assemble(
    archive_path: Path, cache_root: Path, numbers: list[int] | None, max_mb: int | None
) -> tuple[dict[str, pd.DataFrame], dict]:
    """Do all the steps and return the tables."""
    files = extract.current_flow_files(archive_path, cache_root, max_mb, numbers)
    with zipfile.ZipFile(archive_path) as archive:
        traces = extract.select_traces(extract.list_traces(archive), numbers)
        truth = label.parse_ground_truth(extract.read_ground_truth(archive))

    # Everything below keeps this order
    flows = label.load_flows(files, extra_columns=["application_name", *fan.MEASURE_COLUMNS])
    records = audit_traces(files, flows)
    coverage = label.time_ranges(files)
    labelling = label.label_flows(flows, truth, None if max_mb is None else coverage)
    flows = pd.concat([flows, labelling.flows[list(LABEL_COLUMNS)]], axis=1)
    flows = dataset.prepare_dataset(flows, truth)

    split = splits.make_split(flows)
    views = fan.fan_views(flows, split.rows["fold"].to_numpy())
    renamed = [table.set_axis([_view_column(view, name) for name in table], axis=1) for view, table in views.items()]
    fan_table = pd.concat([flows["flow_id"], *renamed], axis=1)
    audit = {
        "traces": {
            "processed": len(files),
            "skipped": [
                {"trace": trace.number, "identical_to": trace.duplicate_of}
                for trace in traces
                if trace.duplicate_of is not None
            ],
            "sample_mb": max_mb,
        },
        "totals": sum_traces(records),
        "ground_truth": audit_ground_truth(flows, truth, labelling, coverage),
        "cutoff": audit_cutoff(flows, int(truth["last_timestamp_ms"].max())),
        "applications": audit_split(split),
        "split_issues": split.issues.to_dict("records"),
        "per_trace": records,
    }
    return {FLOWS: flows, SPLITS: split.rows, FAN_VIEWS: fan_table}, audit


def run(
    archive_path: Path = config.DATASET_ZIP,
    cache_root: Path = config.CACHE_DIR,
    full_audit: Path = config.DATASET_AUDIT,
    numbers: list[int] | None = None,
    max_mb: int | None = None,
    force: bool = False,
) -> dict:
    """Build the dataset, or a small sample."""
    if numbers is not None and max_mb is None:
        raise ValueError("a selection of traces is only allowed for a sample")
    place = Place(cache_root, max_mb)
    cache_root.mkdir(parents=True, exist_ok=True)
    with ResourceMonitor(cache_root) as monitor:
        rebuilt = extract.run(archive_path, cache_root, numbers, max_mb, force)
        print(f"{len(rebuilt)} traces extracted, building the tables", flush=True)
        with extract.exclusive_cache(extract.CachePaths(cache_root, max_mb)):
            tables, audit = assemble(archive_path, cache_root, numbers, max_mb)
            _check_limits(monitor.peaks())
            build_id = publish(tables, place, describe_inputs(archive_path, numbers, max_mb))
        peaks = monitor.peaks()
        _check_limits(peaks)
    audit = {"build_id": build_id, **audit, "resources": {"traces_extracted": len(rebuilt), **peaks}}
    target = place.audit(full_audit)
    if _keeps_measures(target, audit):
        print("same result as before: the audit is unchanged", flush=True)
    else:
        _write_audit(audit, target)
    return audit


def open_build(
    archive_path: Path = config.DATASET_ZIP,
    cache_root: Path = config.CACHE_DIR,
    numbers: list[int] | None = None,
    max_mb: int | None = None,
) -> fan.FlowViews:
    """Load the tables for the models."""
    place = Place(cache_root, max_mb)
    valid_build_id(place, describe_inputs(archive_path, numbers, max_mb))
    columns = ["flow_id", "label", "application", *fan.MEASURE_COLUMNS]
    flows = pd.read_parquet(place.table(FLOWS), columns=columns)
    split = splits.split_from_rows(pd.read_parquet(place.table(SPLITS)))
    fan_table = pd.read_parquet(place.table(FAN_VIEWS)).set_index("flow_id")
    views = {
        view: fan_table[[_view_column(view, name) for name in dataset.FAN_FEATURES]].set_axis(
            list(dataset.FAN_FEATURES), axis=1
        )
        for view in fan.VIEWS
    }
    return fan.FlowViews(flows, split, views=views)


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m flowclass.build", description=__doc__.splitlines()[0])
    parser.add_argument(
        "--sample",
        type=extract.positive_int,
        nargs="?",
        const=config.SAMPLE_MB,
        metavar="MB",
        help=f"use only the first megabytes of a few traces (default size: {config.SAMPLE_MB})",
    )
    parser.add_argument(
        "--traces", type=extract.trace_numbers, help=f"traces of the sample (default: {config.SAMPLE_TRACES})"
    )
    parser.add_argument("--force", action="store_true", help="extract again even if the cached flows are current")
    options = parser.parse_args(arguments)
    numbers = options.traces
    if options.sample is None and numbers is not None:
        parser.error("--traces needs --sample")
    if options.sample is not None and numbers is None:
        numbers = list(config.SAMPLE_TRACES)
    extract.stop_cleanly_on_signals()
    audit = run(numbers=numbers, max_mb=options.sample, force=options.force)
    rate = audit["ground_truth"]["match_rate"]
    print(f"build {audit['build_id']}: {audit['totals']['flows']} flows,", end=" ")
    print(f"{audit['ground_truth']['attack_flows']} attacks, match rate", "unknown" if rate is None else f"{rate:.2%}")
    peaks = audit["resources"]
    print(f"peak memory {peaks['peak_memory_bytes'] / 1e9:.2f} GB, peak disk {peaks['peak_disk_bytes'] / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
