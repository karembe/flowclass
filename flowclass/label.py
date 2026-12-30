"""We label the flows with the attacks of TRAIN.gt."""

import argparse
import io
import ipaddress
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from flowclass import config, extract

# Times in TRAIN.gt are in seconds, so we accept 1 second of difference
TOLERANCE_MS = 1000

FIVE_TUPLE = ["src_ip", "src_port", "dst_ip", "dst_port", "protocol"]
ROW_TIMES = ["first_timestamp_ms", "last_timestamp_ms"]
ROW_COLUMNS = ROW_TIMES + FIVE_TUPLE
FLOW_TIMES = ["bidirectional_first_seen_ms", "bidirectional_last_seen_ms"]
FLOW_COLUMNS = ["flow_id", "trace"] + FIVE_TUPLE + FLOW_TIMES
# Same key for both directions
JOIN_KEY = ["protocol", "low_end", "high_end"]

EXACT = "exact"
TOLERANCE = "tolerance"
AMBIGUOUS = "ambiguous"
UNLABELLED = "unlabelled"

BEFORE_LAST_TIME = "before_last_time"
AFTER_LAST_TIME = "after_last_time"


@dataclass(frozen=True)
class Labelling:
    """Result of the labelling."""

    flows: pd.DataFrame
    unmatched_rows: pd.DataFrame
    counts: dict


def parse_ground_truth(content: bytes) -> pd.DataFrame:
    """Read TRAIN.gt."""
    rows = pd.read_csv(io.BytesIO(content))
    missing = set(ROW_COLUMNS) - set(rows.columns)
    if missing:
        raise ValueError(f"columns missing in the ground truth: {sorted(missing)}")
    if rows[ROW_COLUMNS].isna().any().any():
        raise ValueError("the ground truth has empty values")
    return rows


def join_keys(table: pd.DataFrame) -> pd.DataFrame:
    """Same key for both directions of a conversation."""
    source = (table["src_ip"].astype(str) + ":" + table["src_port"].astype(str)).to_numpy(dtype=object)
    destination = (table["dst_ip"].astype(str) + ":" + table["dst_port"].astype(str)).to_numpy(dtype=object)
    forward = source <= destination
    return pd.DataFrame(
        {
            "protocol": table["protocol"].to_numpy(dtype=np.int64),
            "low_end": np.where(forward, source, destination),
            "high_end": np.where(forward, destination, source),
        }
    )


def _candidate_pairs(flows: pd.DataFrame, rows: pd.DataFrame) -> pd.DataFrame:
    """Find the flows and attacks with the same key and close times."""
    flow_side = join_keys(flows)
    flow_side["flow"] = np.arange(len(flows))
    flow_side["flow_first"] = flows[FLOW_TIMES[0]].to_numpy(dtype=np.int64)
    flow_side["flow_last"] = flows[FLOW_TIMES[1]].to_numpy(dtype=np.int64)
    row_side = join_keys(rows)
    row_side["row"] = np.arange(len(rows))
    row_side["row_first"] = rows[ROW_TIMES[0]].to_numpy(dtype=np.int64)
    row_side["row_last"] = rows[ROW_TIMES[1]].to_numpy(dtype=np.int64)
    pairs = flow_side.merge(row_side, on=JOIN_KEY)
    # Zero or less means that they overlap
    gap = np.maximum(pairs["row_first"] - pairs["flow_last"], pairs["flow_first"] - pairs["row_last"])
    pairs["exact"] = gap <= 0
    return pairs.loc[gap <= TOLERANCE_MS, ["flow", "row", "exact"]]


def _rows_inside(rows: pd.DataFrame, coverage: list[tuple[int, int]] | None) -> np.ndarray:
    if coverage is None:
        return np.ones(len(rows), dtype=bool)
    # We join the captures that touch each other
    ranges = []
    for start, end in sorted(coverage):
        if start > end:
            continue
        if ranges and start <= ranges[-1][1]:
            left, right = ranges[-1]
            ranges[-1] = (left, max(right, end))
        else:
            ranges.append((start, end))
    inside = np.zeros(len(rows), dtype=bool)
    for start, end in ranges:
        inside |= ((rows[ROW_TIMES[0]] >= start) & (rows[ROW_TIMES[1]] <= end)).to_numpy()
    return inside


def _attacker_flows(flows: pd.DataFrame) -> np.ndarray:
    """Flows with one side in the attacker network."""
    network = ipaddress.ip_network(config.ATTACKER_NETWORK)
    addresses = pd.unique(pd.concat([flows["src_ip"], flows["dst_ip"]], ignore_index=True))
    attackers = [address for address in addresses if ipaddress.ip_address(address) in network]
    return (flows["src_ip"].isin(attackers) | flows["dst_ip"].isin(attackers)).to_numpy()


def label_flows(
    flows: pd.DataFrame, ground_truth: pd.DataFrame, coverage: list[tuple[int, int]] | None = None
) -> Labelling:
    """Label all the flows, 1 for attack and 0 for the rest."""
    rows = ground_truth.drop_duplicates().reset_index(drop=True)

    near = _candidate_pairs(flows, rows)
    # We use the tolerance only when nothing overlaps
    has_exact = near["row"].isin(near.loc[near["exact"], "row"])
    kept = near[near["exact"] | ~has_exact]

    reached = kept.groupby("row")["flow"].transform("size")
    labelled = np.zeros(len(flows), dtype=bool)
    labelled[kept["flow"]] = True
    match = np.full(len(flows), UNLABELLED, dtype=object)
    match[kept["flow"]] = TOLERANCE
    match[kept.loc[kept["exact"], "flow"]] = EXACT
    # One attack can match several flows
    match[kept.loc[reached > 1, "flow"]] = AMBIGUOUS

    matched_rows = np.zeros(len(rows), dtype=bool)
    matched_rows[kept["row"]] = True
    inside = _rows_inside(rows, coverage)
    refused = np.zeros(len(flows), dtype=bool)
    refused[near["flow"]] = True
    refused &= ~labelled

    attackers = _attacker_flows(flows) & ~labelled
    after = flows[FLOW_TIMES[0]].to_numpy() > rows[ROW_TIMES[1]].max()
    unlabelled_attacker = np.where(attackers, np.where(after, AFTER_LAST_TIME, BEFORE_LAST_TIME), "")

    counted = int(inside.sum())
    matched_counted = int((matched_rows & inside).sum())
    counts = {
        "ground_truth_rows": len(ground_truth),
        "duplicate_rows_dropped": len(ground_truth) - len(rows),
        "rows_outside_coverage": len(rows) - counted,
        "rows_counted": counted,
        "rows_matched": matched_counted,
        "rows_matched_outside_coverage": int(matched_rows.sum()) - matched_counted,
        "rows_unmatched_inside_coverage": counted - matched_counted,
        "rows_unmatched": int((~matched_rows).sum()),
        "match_rate": matched_counted / counted if counted else None,
        "flows": len(flows),
        "attack_flows": int(labelled.sum()),
        "exact_flows": int((match == EXACT).sum()),
        "tolerance_flows": int((match == TOLERANCE).sum()),
        "ambiguous_flows": int((match == AMBIGUOUS).sum()),
        "unverified_negative_flows": int((~labelled).sum()),
        "neighbour_flows_refused": int(refused.sum()),
        "unlabelled_attacker_flows_before_last_time": int((unlabelled_attacker == BEFORE_LAST_TIME).sum()),
        "unlabelled_attacker_flows_after_last_time": int((unlabelled_attacker == AFTER_LAST_TIME).sum()),
    }
    result = pd.DataFrame({"label": labelled.astype(np.uint8), "match": match}, index=flows.index)
    result["refused_neighbour"] = refused
    result["unlabelled_attacker"] = unlabelled_attacker
    if "flow_id" in flows:
        result.insert(0, "flow_id", flows["flow_id"])
    unmatched = rows[~matched_rows].assign(inside_coverage=inside[~matched_rows])
    return Labelling(result, unmatched.reset_index(drop=True), counts)


def load_flows(files: dict[int, Path], extra_columns: list[str] | None = None) -> pd.DataFrame:
    """Load the columns we need."""
    columns = FLOW_COLUMNS + (extra_columns or [])
    tables = [pq.read_table(path, columns=columns).to_pandas() for path in files.values()]
    # We sort to always have the same order
    return pd.concat(tables, ignore_index=True).sort_values("flow_id", ignore_index=True)


def time_ranges(files: dict[int, Path]) -> list[tuple[int, int]]:
    ranges = (extract.packet_time_range(path) for path in files.values())
    return [time_range for time_range in ranges if time_range is not None]


def run(archive_path: Path, cache_root: Path, numbers: list[int] | None = None, max_mb: int | None = None) -> Labelling:
    """Label the flows we extracted."""
    files = extract.current_flow_files(archive_path, cache_root, max_mb, numbers)
    if not files:
        raise ValueError("no trace to label: the requested traces are duplicates of others")
    with zipfile.ZipFile(archive_path) as archive:
        ground_truth = parse_ground_truth(extract.read_ground_truth(archive))
    flows = load_flows(files)
    partial = max_mb is not None or numbers is not None
    return label_flows(flows, ground_truth, time_ranges(files) if partial else None)


def main(arguments: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m flowclass.label", description=__doc__.splitlines()[0])
    parser.add_argument("--traces", type=extract.trace_numbers, help="trace numbers separated by commas (default: all)")
    parser.add_argument("--max-mb", type=extract.positive_int, help="use the samples of this size")
    options = parser.parse_args(arguments)
    result = run(config.DATASET_ZIP, config.CACHE_DIR, options.traces, options.max_mb)
    for name, value in result.counts.items():
        print(f"{name}: {value:.2%}" if name == "match_rate" and value is not None else f"{name}: {value}")


if __name__ == "__main__":
    main()
