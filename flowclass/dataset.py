"""Build the metadata for one global split and define the inputs allowed in a model."""

import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from flowclass import config, extract, label

APPLICATIONS = ("HTTP", "IMAP", "DNS", "SMTP", "ICMP", "SSH", "FTP", "OTHER")
MASTER_NAMES = {name: name for name in APPLICATIONS} | {
    "IMAPS": "IMAP",
    "SMTPS": "SMTP",
    "FTP_CONTROL": "FTP",
    "FTP_DATA": "FTP",
}
SCOPES = ("covered", "later")
POOLED = "pooled"
FULL = "full"

# Select by name, never by dtype. Many identifiers also happen to be numbers.
VOLUME_FEATURES = tuple(
    f"{direction}_{measure}"
    for direction in extract.DIRECTIONS
    for measure in ("duration_ms", "packets", "bytes")
)
STATISTIC_FEATURES = tuple(
    f"{direction}_{stat}_{measure}"
    for direction in extract.DIRECTIONS
    for measure in ("ps", "piat_ms")
    for stat in ("min", "mean", "stddev", "max")
)
FLAG_FEATURES = tuple(
    f"{direction}_{flag}_packets" for direction in extract.DIRECTIONS for flag in extract.TCP_FLAGS
)
FAN_FEATURES = ("src_fan_in", "src_fan_out", "dst_fan_in", "dst_fan_out")
FEATURE_COLUMNS = VOLUME_FEATURES + STATISTIC_FEATURES + FLAG_FEATURES + FAN_FEATURES


def features(flows: pd.DataFrame) -> pd.DataFrame:
    """Keep the original values. Any fitted preprocessing belongs inside a training fold."""
    selected = flows.loc[:, list(FEATURE_COLUMNS)]
    if not selected.columns.is_unique or not all(pd.api.types.is_numeric_dtype(t) for t in selected.dtypes):
        raise ValueError("each allowed feature must appear once and be numeric")
    return selected


def applications(names: pd.Series) -> pd.Series:
    """Map each distinct nDPI name once, including compound names such as HTTP.BitTorrent."""
    codes, unique = pd.factorize(names, use_na_sentinel=False)
    mapped = [MASTER_NAMES.get(str(name).partition(".")[0].upper(), "OTHER") for name in unique]
    categories = pd.Categorical(np.array(mapped, dtype=object)[codes], categories=APPLICATIONS)
    return pd.Series(categories, index=names.index, name="application")


def check_applications(values: pd.Series) -> None:
    """HTTP and SSH are required in the whole dataset, even if absent from a particular fold."""
    present = set(values.unique())
    missing = {"HTTP", "SSH"} - present
    if missing:
        raise ValueError(f"required applications missing: {sorted(missing)}")
    if present - set(APPLICATIONS):
        raise ValueError("unexpected application, map nDPI names before splitting")


def connection_groups(flows: pd.DataFrame) -> pd.Series:
    """Name each connection by its smallest flow ID, independent of capture or input order."""
    ids = flows["flow_id"]
    if ids.isna().any() or not ids.is_unique:
        raise ValueError("flow_id must be present and unique")
    if flows.empty:
        return ids.rename("group_id")

    # Encode addresses jointly so a reversed pair uses exactly the same two codes.
    addresses, _ = pd.factorize(pd.concat([flows.src_ip, flows.dst_ip], ignore_index=True))
    source, destination = np.split(addresses, 2)
    protocol = flows.protocol.to_numpy()
    # TCP, UDP, DCCP, SCTP and UDP-Lite have ports, even when a port number is zero.
    ported = np.isin(protocol, [6, 17, 33, 132, 136])
    source = source * 65536 + np.where(ported, flows.src_port, 0)
    destination = destination * 65536 + np.where(ported, flows.dst_port, 0)
    low, high = np.minimum(source, destination), np.maximum(source, destination)
    transport = np.where(ported, protocol, 0)
    start = flows[label.FLOW_TIMES[0]].to_numpy()
    order = np.lexsort((start, high, low, transport))
    boundary = np.ones(len(order), dtype=bool)
    boundary[1:] = (
        (np.diff(transport[order]) != 0) | (np.diff(low[order]) != 0) | (np.diff(high[order]) != 0)
    )

    # Portless traffic comes first in this order. A short nested flow must not hide
    # a longer interval that still bridges the gap to the next flow of this pair.
    count = int((~ported).sum())
    if count:
        rows = order[:count]
        pair = boundary[:count].cumsum()
        end = flows[label.FLOW_TIMES[1]].iloc[rows]
        latest = end.groupby(pair, sort=False).cummax().to_numpy()
        boundary[1:count] |= start[rows[1:]] - latest[:-1] > config.IDLE_TIMEOUT * 1000

    values = ids.to_numpy()
    first = np.flatnonzero(boundary)
    group = np.empty_like(values)
    lengths = np.diff(np.append(first, len(order)))
    group[order] = np.repeat(np.minimum.reduceat(values[order], first), lengths)
    return pd.Series(group, index=flows.index, name="group_id")


def prepare_dataset(flows: pd.DataFrame, ground_truth: pd.DataFrame) -> pd.DataFrame:
    """Add split metadata to labelled flows. The cutoff says nothing about label reliability."""
    cutoff = ground_truth["last_timestamp_ms"].max()
    if pd.isna(cutoff):
        raise ValueError("TRAIN.gt has no last timestamp")
    application = applications(flows["application_name"])
    check_applications(application)
    covered = flows[label.FLOW_TIMES[0]] <= cutoff
    return flows.assign(
        application=application,
        group_id=connection_groups(flows),
        scope=pd.Categorical(np.where(covered, "covered", "later"), categories=SCOPES),
    )


def load_dataset(
    archive_path: Path = config.DATASET_ZIP,
    cache_root: Path = config.CACHE_DIR,
    numbers: list[int] | None = None,
    max_mb: int | None = None,
    extra_columns: tuple[str, ...] = (),
) -> pd.DataFrame:
    """Read split metadata (and extra_columns) from validated caches. Correlate across all traces."""
    files = extract.current_flow_files(archive_path, cache_root, max_mb, numbers)
    if not files:
        raise ValueError("no traces to split")
    with zipfile.ZipFile(archive_path) as archive:
        truth = label.parse_ground_truth(extract.read_ground_truth(archive))
    flows = label.load_flows(files, extra_columns=["application_name", *extra_columns])
    flows["label"] = label.label_flows(flows, truth).flows["label"]
    return prepare_dataset(flows, truth)
