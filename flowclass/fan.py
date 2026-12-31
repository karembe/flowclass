"""We compute fan-in and fan-out without using the test flows."""

import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

from flowclass import config, dataset, label, splits

VIEWS = (splits.HOLDOUT, *splits.FOLDS)
MEASURE_COLUMNS = dataset.VOLUME_FEATURES + dataset.STATISTIC_FEATURES + dataset.FLAG_FEATURES


def _open_intervals(opens: np.ndarray, closes: np.ndarray, queries: np.ndarray) -> np.ndarray:
    """Count the intervals open at a given time."""
    return np.searchsorted(opens, queries, side="right") - np.searchsorted(closes, queries, side="right")


def fan_counts(
    source: np.ndarray, destination: np.ndarray, start_ms: np.ndarray, visible: np.ndarray, window_ms: int
) -> np.ndarray:
    """Compute fan-in and fan-out for each flow."""
    counts = np.zeros((len(start_ms), len(dataset.FAN_FEATURES)), dtype=np.int64)
    if not len(start_ms):
        return counts
    time = start_ms - start_ms.min()
    span = int(time.max()) + window_ms + 1
    addresses = int(max(source.max(), destination.max())) + 1
    if span * max(addresses, len(time)) > np.iinfo(np.int64).max:
        raise OverflowError("time range and number of flows are too large for one sweep")

    queried = {"src": source, "dst": destination}
    # Fan-out is from source to destination, fan-in is the opposite
    for direction, address, peer in (("out", source, destination), ("in", destination, source)):
        contact = pd.factorize(address * addresses + peer)[0]
        rows = np.flatnonzero(visible)
        rows = rows[np.lexsort((time[rows], contact[rows]))]
        # New contact, or no contact for more than the window
        first = np.ones(len(rows), dtype=bool)
        first[1:] = (np.diff(contact[rows]) != 0) | (np.diff(time[rows]) > window_ms)
        last = np.ones(len(rows), dtype=bool)
        last[:-1] = first[1:]
        opened, closed = time[rows[first]], time[rows[last]] + window_ms

        # Do we already count this contact?
        key = contact[rows[first]] * span
        known = _open_intervals(key + opened, key + closed, contact * span + time) > 0

        key = address[rows[first]] * span
        opens, closes = np.sort(key + opened), np.sort(key + closed)
        for end, who in queried.items():
            column = dataset.FAN_FEATURES.index(f"{end}_fan_{direction}")
            # We also count the flow itself
            itself = (who == address) & ~known
            counts[:, column] = _open_intervals(opens, closes, who * span + time) + itself
    return counts


def _window_milliseconds(window_seconds: float) -> int:
    """Convert the window to milliseconds."""
    if not (math.isfinite(window_seconds) and window_seconds > 0):
        raise ValueError("the window must be a positive number of seconds")
    return math.ceil(Fraction(str(float(window_seconds))) * 1000)


def fan_views(
    flows: pd.DataFrame, fold: np.ndarray, window_seconds: float = config.FAN_WINDOW_SECONDS
) -> dict[int, pd.DataFrame]:
    """Compute the fan features for the test and for each fold."""
    window_ms = _window_milliseconds(window_seconds)
    fold = np.asarray(fold)
    if len(fold) != len(flows) or not np.isin(fold, VIEWS).all():
        raise ValueError("expected one partition number from 0 to 5 per flow")
    codes, _ = pd.factorize(pd.concat([flows["src_ip"], flows["dst_ip"]], ignore_index=True))
    source, destination = np.split(codes.astype(np.int64), 2)
    start = flows[label.FLOW_TIMES[0]].to_numpy(dtype=np.int64)

    views = {}
    for view in VIEWS:
        # Only the training flows are visible
        visible = (fold != splits.HOLDOUT) & (fold != view)
        values = fan_counts(source, destination, start, visible, window_ms).astype(np.float64)
        if view != splits.HOLDOUT:
            values[fold == splits.HOLDOUT] = np.nan
        views[view] = pd.DataFrame(values, index=flows.index, columns=list(dataset.FAN_FEATURES))
    return views


def capture_fan(flows: pd.DataFrame, window_seconds: float = config.FAN_WINDOW_SECONDS) -> pd.DataFrame:
    """Compute the fan features of a new capture, where every flow is visible."""
    codes, _ = pd.factorize(pd.concat([flows["src_ip"], flows["dst_ip"]], ignore_index=True))
    source, destination = np.split(codes.astype(np.int64), 2)
    start = flows[label.FLOW_TIMES[0]].to_numpy(dtype=np.int64)
    values = fan_counts(source, destination, start, np.ones(len(flows), dtype=bool), _window_milliseconds(window_seconds))
    return pd.DataFrame(values.astype(np.float64), index=flows.index, columns=list(dataset.FAN_FEATURES))


@dataclass(frozen=True)
class Subset:
    """Data ready for a model."""

    flow_id: np.ndarray
    features: pd.DataFrame
    labels: pd.Series
    applications: pd.Series

    def only(self, application: str) -> "Subset":
        """Keep only one application."""
        if application not in dataset.APPLICATIONS:
            raise ValueError(f"unknown application: {application}")
        keep = (self.applications == application).to_numpy()
        return Subset(self.flow_id[keep], self.features[keep], self.labels[keep], self.applications[keep])


class FlowViews:
    """Gives the data to the models and protects the test set."""

    def __init__(
        self,
        data: pd.DataFrame,
        split: splits.Split,
        window_seconds: float = config.FAN_WINDOW_SECONDS,
        views: dict[int, pd.DataFrame] | None = None,
    ):
        self.split = split
        self._data = data.set_index("flow_id").sort_index()
        if not np.array_equal(self._data.index.to_numpy(), split.rows["flow_id"].to_numpy()):
            raise ValueError("the split was not made from these flows")
        self._fold = pd.Series(split.rows["fold"].to_numpy(), index=self._data.index)
        if views is None:
            views = fan_views(self._data, self._fold.to_numpy(), window_seconds)
        if set(views) != set(VIEWS) or not all(view.index.equals(self._data.index) for view in views.values()):
            raise ValueError("the fan views were not made from these flows")
        self._fan = views

    def select(self, flow_ids: np.ndarray, view: int = splits.HOLDOUT) -> Subset:
        """Return the features of the flows we asked for."""
        if view not in VIEWS:
            raise ValueError(f"unknown view: {view}")
        position = self._data.index.get_indexer(flow_ids)
        if (position < 0).any():
            raise ValueError("unknown flow ID")
        if view != splits.HOLDOUT and (self._fold.to_numpy()[position] == splits.HOLDOUT).any():
            raise ValueError("outer test rows cannot be used in a fold view")
        rows = self._data.iloc[position]
        fan = self._fan[view].iloc[position]
        return Subset(
            rows.index.to_numpy(),
            dataset.features(pd.concat([rows[list(MEASURE_COLUMNS)], fan], axis=1)),
            rows["label"],
            rows["application"],
        )

    def load(
        self, application: str = dataset.POOLED, scope: str = dataset.FULL, view: int = splits.HOLDOUT
    ) -> tuple[Subset, Subset]:
        """Return the training data and the evaluation data."""
        training, evaluation = self.split.partition(application, scope, view)
        return self.select(training, view), self.select(evaluation, view)


def open_views(
    archive_path: Path = config.DATASET_ZIP,
    cache_root: Path = config.CACHE_DIR,
    numbers: list[int] | None = None,
    max_mb: int | None = None,
    window_seconds: float = config.FAN_WINDOW_SECONDS,
    seed: int = config.RANDOM_SEED,
) -> FlowViews:
    """Prepare the data from the extracted flows."""
    data = dataset.load_dataset(archive_path, cache_root, numbers, max_mb, MEASURE_COLUMNS)
    return FlowViews(data, splits.make_split(data, seed), window_seconds)
