"""Label the extracted flows with the attacks listed in TRAIN.gt.

A ground truth row can label a flow when both have the same 5-tuple (addresses, ports, protocol),
in either direction, and their time intervals meet. Label 1 means attack. Label 0 means "not listed":
TRAIN.gt only lists attacks, so these flows are unverified negatives, not proven normal traffic.
"""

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

# Ground truth times are rounded to the second, so a row may miss its flow by up to this much
TOLERANCE_MS = 1000

FIVE_TUPLE = ["src_ip", "src_port", "dst_ip", "dst_port", "protocol"]
ROW_TIMES = ["first_timestamp_ms", "last_timestamp_ms"]
ROW_COLUMNS = ROW_TIMES + FIVE_TUPLE
FLOW_TIMES = ["bidirectional_first_seen_ms", "bidirectional_last_seen_ms"]
FLOW_COLUMNS = ["flow_id", "trace"] + FIVE_TUPLE + FLOW_TIMES
# Both directions of a conversation get the same key
JOIN_KEY = ["protocol", "low_end", "high_end"]

# Possible values of the "match" column
EXACT = "exact"
TOLERANCE = "tolerance"
AMBIGUOUS = "ambiguous"
UNLABELLED = "unlabelled"

# Possible values of the "unlabelled_attacker" column, besides the empty text
BEFORE_LAST_TIME = "before_last_time"
AFTER_LAST_TIME = "after_last_time"


@dataclass(frozen=True)
class Labelling:
    """Result of the labelling.

    flows has one line per input flow, with the same index: "flow_id" (if given), "label" (0 or 1),
    "match", "refused_neighbour" (only the tolerance reached it, and its row overlaps another flow) and
    "unlabelled_attacker" (before or after the last ground truth time, empty for the other flows).
    unmatched_rows holds all the ground truth rows that reach no flow; "inside_coverage" tells
    whether each one counts in the match rate.
    In counts, rows_matched and rows_counted are the numerator and denominator of the rate.
    rows_unmatched counts all unmatched rows, including those outside the sample.
    """

    flows: pd.DataFrame
    unmatched_rows: pd.DataFrame
    counts: dict


def parse_ground_truth(content: bytes) -> pd.DataFrame:
    """Read the CSV content of TRAIN.gt and check that no needed value is missing."""
    rows = pd.read_csv(io.BytesIO(content))
    missing = set(ROW_COLUMNS) - set(rows.columns)
    if missing:
        raise ValueError(f"columns missing in the ground truth: {sorted(missing)}")
    if rows[ROW_COLUMNS].isna().any().any():
        raise ValueError("the ground truth has empty values")
    return rows


def _join_keys(table: pd.DataFrame) -> pd.DataFrame:
    """Write the two ends of each conversation as "address:port", in a fixed order."""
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
    """List the (flow, row) pairs with the same 5-tuple that are at most the tolerance apart.

    The merge is a hash join: only flows and rows that share a key are ever put side by side.
    Flows and rows are given by their position.
    """
    flow_side = _join_keys(flows)
    flow_side["flow"] = np.arange(len(flows))
    flow_side["flow_first"] = flows[FLOW_TIMES[0]].to_numpy(dtype=np.int64)
    flow_side["flow_last"] = flows[FLOW_TIMES[1]].to_numpy(dtype=np.int64)
    row_side = _join_keys(rows)
    row_side["row"] = np.arange(len(rows))
    row_side["row_first"] = rows[ROW_TIMES[0]].to_numpy(dtype=np.int64)
    row_side["row_last"] = rows[ROW_TIMES[1]].to_numpy(dtype=np.int64)
    pairs = flow_side.merge(row_side, on=JOIN_KEY)
    # Time between the two intervals; zero or less means that they overlap
    gap = np.maximum(pairs["row_first"] - pairs["flow_last"], pairs["flow_first"] - pairs["row_last"])
    pairs["exact"] = gap <= 0
    return pairs.loc[gap <= TOLERANCE_MS, ["flow", "row", "exact"]]


def _rows_inside(rows: pd.DataFrame, coverage: list[tuple[int, int]] | None) -> np.ndarray:
    """Count a row only if the sample covers its whole interval without a gap."""
    if coverage is None:
        return np.ones(len(rows), dtype=bool)
    # Two captures can overlap. A row crossing their boundary is still fully covered.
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
    """Tell which flows have one end in the attacker network."""
    network = ipaddress.ip_network(config.ATTACKER_NETWORK)
    addresses = pd.unique(pd.concat([flows["src_ip"], flows["dst_ip"]], ignore_index=True))
    attackers = [address for address in addresses if ipaddress.ip_address(address) in network]
    return (flows["src_ip"].isin(attackers) | flows["dst_ip"].isin(attackers)).to_numpy()


def label_flows(
    flows: pd.DataFrame, ground_truth: pd.DataFrame, coverage: list[tuple[int, int]] | None = None
) -> Labelling:
    """Label all flows in one call, so that a row split over two traces is seen as a whole.

    coverage lists the (start, end) times of partial data, such as samples: only the rows fully
    inside the covered time ranges are counted in the match rate. It does not change any label.
    """
    rows = ground_truth.drop_duplicates().reset_index(drop=True)

    near = _candidate_pairs(flows, rows)
    # The tolerance only serves rows that overlap no flow: the others must not spill on neighbours
    has_exact = near["row"].isin(near.loc[near["exact"], "row"])
    kept = near[near["exact"] | ~has_exact]

    reached = kept.groupby("row")["flow"].transform("size")
    labelled = np.zeros(len(flows), dtype=bool)
    labelled[kept["flow"]] = True
    match = np.full(len(flows), UNLABELLED, dtype=object)
    match[kept["flow"]] = TOLERANCE
    match[kept.loc[kept["exact"], "flow"]] = EXACT
    # Written last: a flow of a row that reaches several flows stays ambiguous
    match[kept.loc[reached > 1, "flow"]] = AMBIGUOUS

    matched_rows = np.zeros(len(rows), dtype=bool)
    matched_rows[kept["row"]] = True
    inside = _rows_inside(rows, coverage)
    # A neighbour can still be labelled by another row. Only flag flows left negative.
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
    """Read the columns needed for labelling from the files given by current_flow_files."""
    columns = FLOW_COLUMNS + (extra_columns or [])
    tables = [pq.read_table(path, columns=columns).to_pandas() for path in files.values()]
    # The order of the rows in a file can change from one extraction to another
    return pd.concat(tables, ignore_index=True).sort_values("flow_id", ignore_index=True)


def time_ranges(files: dict[int, Path]) -> list[tuple[int, int]]:
    """Give the time range of the packets read from each capture."""
    ranges = (extract.packet_time_range(path) for path in files.values())
    return [time_range for time_range in ranges if time_range is not None]


def run(archive_path: Path, cache_root: Path, numbers: list[int] | None = None, max_mb: int | None = None) -> Labelling:
    """Label the cached flows of the requested traces, or of all of them."""
    files = extract.current_flow_files(archive_path, cache_root, max_mb, numbers)
    if not files:
        raise ValueError("no trace to label: the requested traces are duplicates of others")
    with zipfile.ZipFile(archive_path) as archive:
        ground_truth = parse_ground_truth(extract.read_ground_truth(archive))
    flows = load_flows(files)
    # With samples or a selection of traces, most rows point to data that was not read
    partial = max_mb is not None or numbers is not None
    return label_flows(flows, ground_truth, time_ranges(files) if partial else None)


def main(arguments: list[str] | None = None) -> None:
    """Command line entry point: print the figures of the labelling."""
    parser = argparse.ArgumentParser(prog="python -m flowclass.label", description=__doc__.splitlines()[0])
    parser.add_argument("--traces", type=extract.trace_numbers, help="trace numbers separated by commas (default: all)")
    parser.add_argument("--max-mb", type=extract.positive_int, help="use the samples of this size")
    options = parser.parse_args(arguments)
    result = run(config.DATASET_ZIP, config.CACHE_DIR, options.traces, options.max_mb)
    for name, value in result.counts.items():
        print(f"{name}: {value:.2%}" if name == "match_rate" and value is not None else f"{name}: {value}")


if __name__ == "__main__":
    main()
