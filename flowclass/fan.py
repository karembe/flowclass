"""Fan-in and fan-out features that respect the train/test split, and the loader used by the models.

For a flow starting at time t, the window is (t - T, t]: it includes t and excludes t - T.
fan_out of an address is the number of distinct addresses it contacted (it was the source).
fan_in of an address is the number of distinct addresses that contacted it (it was the destination).

A "view" says which flows form the history that can be counted:
  view 0 (holdout): all training flows;
  view k (fold k):  the training flows outside fold k.
In every view a flow sees that history plus itself. So a training row and a held-out row follow the
same rule, and held-out flows never change the values of any other row.
"""

import math
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

from flowclass import config, dataset, extract, label, splits

VIEWS = (splits.HOLDOUT, *splits.FOLDS)
# Columns read from the flow files, on top of what the labelling already reads
MEASURE_COLUMNS = dataset.VOLUME_FEATURES + dataset.STATISTIC_FEATURES + dataset.FLAG_FEATURES


def _open_intervals(opens: np.ndarray, closes: np.ndarray, queries: np.ndarray) -> np.ndarray:
    """Count, for each query "key * span + time", the intervals of its key that contain that time.

    opens and closes are sorted and hold "key * span + time" too. Every earlier key has as many
    opens as closes, so those cancel out in the subtraction and only the queried key remains.
    """
    return np.searchsorted(opens, queries, side="right") - np.searchsorted(closes, queries, side="right")


def fan_counts(
    source: np.ndarray, destination: np.ndarray, start_ms: np.ndarray, visible: np.ndarray, window_ms: int
) -> np.ndarray:
    """Return one line per flow with the columns of dataset.FAN_FEATURES, in the same row order.

    source and destination are address numbers from the same numbering, starting at 0. visible marks
    the flows of the history. Instead of moving a window flow by flow, we turn each visible contact
    (address -> peer) into the time interval during which it counts, [start, start + window), and
    merge the intervals of the same contact. The fan of an address at time t is then the number of its
    intervals open at t. Only sorting and binary searches are needed: O(n log n).
    """
    counts = np.zeros((len(start_ms), len(dataset.FAN_FEATURES)), dtype=np.int64)
    if not len(start_ms):
        return counts
    time = start_ms - start_ms.min()
    span = int(time.max()) + window_ms + 1
    addresses = int(max(source.max(), destination.max())) + 1
    if span * max(addresses, len(time)) > np.iinfo(np.int64).max:
        raise OverflowError("time range and number of flows are too large for one sweep")

    queried = {"src": source, "dst": destination}
    # fan_out follows contacts from source to destination, fan_in the other way round
    for direction, address, peer in (("out", source, destination), ("in", destination, source)):
        contact = pd.factorize(address * addresses + peer)[0]
        rows = np.flatnonzero(visible)
        rows = rows[np.lexsort((time[rows], contact[rows]))]
        # A new interval starts with a new contact, or after a silence longer than the window
        first = np.ones(len(rows), dtype=bool)
        first[1:] = (np.diff(contact[rows]) != 0) | (np.diff(time[rows]) > window_ms)
        last = np.ones(len(rows), dtype=bool)
        last[:-1] = first[1:]
        opened, closed = time[rows[first]], time[rows[last]] + window_ms

        # Is the contact of each flow already counted by the history?
        key = contact[rows[first]] * span
        known = _open_intervals(key + opened, key + closed, contact * span + time) > 0

        key = address[rows[first]] * span
        opens, closes = np.sort(key + opened), np.sort(key + closed)
        for end, who in queried.items():
            column = dataset.FAN_FEATURES.index(f"{end}_fan_{direction}")
            # The flow itself adds its peer, if this address plays that role in it and the peer is new
            itself = (who == address) & ~known
            counts[:, column] = _open_intervals(opens, closes, who * span + time) + itself
    return counts


def _window_milliseconds(window_seconds: float) -> int:
    """Turn T into a width for start times, which are whole milliseconds.

    A contact counts if its age in milliseconds is below 1000 * T, so for whole ages the width is
    1000 * T rounded up. A fraction keeps the T that was written, exactly: in floats, 0.007 * 1000 is
    slightly above 7 and would wrongly round up to 8.
    """
    if not (math.isfinite(window_seconds) and window_seconds > 0):
        raise ValueError("the window must be a positive number of seconds")
    return math.ceil(Fraction(str(float(window_seconds))) * 1000)


def fan_views(
    flows: pd.DataFrame, fold: np.ndarray, window_seconds: float = config.FAN_WINDOW_SECONDS
) -> dict[int, pd.DataFrame]:
    """Compute the six views over all flows of all traces together, so windows cross file boundaries.

    fold gives the partition of each row of flows (0 is the outer test set). In a fold view the rows
    of the outer test set are left empty (NaN): no development experiment may use them.
    """
    window_ms = _window_milliseconds(window_seconds)
    fold = np.asarray(fold)
    if len(fold) != len(flows) or not np.isin(fold, VIEWS).all():
        raise ValueError("expected one partition number from 0 to 5 per flow")
    codes, _ = pd.factorize(pd.concat([flows["src_ip"], flows["dst_ip"]], ignore_index=True))
    source, destination = np.split(codes.astype(np.int64), 2)
    start = flows[label.FLOW_TIMES[0]].to_numpy(dtype=np.int64)

    views = {}
    for view in VIEWS:
        # For view 0 both conditions say the same: every training flow is visible
        visible = (fold != splits.HOLDOUT) & (fold != view)
        values = fan_counts(source, destination, start, visible, window_ms).astype(np.float64)
        if view != splits.HOLDOUT:
            values[fold == splits.HOLDOUT] = np.nan
        views[view] = pd.DataFrame(values, index=flows.index, columns=list(dataset.FAN_FEATURES))
    return views


@dataclass(frozen=True)
class Subset:
    """Rows ready for a model. All four fields are indexed by flow ID, in the same order."""

    flow_id: np.ndarray
    features: pd.DataFrame
    labels: pd.Series
    applications: pd.Series

    def only(self, application: str) -> "Subset":
        """Keep the rows of one application, to score a pooled model like a dedicated one."""
        if application not in dataset.APPLICATIONS:
            raise ValueError(f"unknown application: {application}")
        keep = (self.applications == application).to_numpy()
        return Subset(self.flow_id[keep], self.features[keep], self.labels[keep], self.applications[keep])


class FlowViews:
    """The only door to model inputs: it always takes the fan columns of the requested view."""

    def __init__(
        self,
        data: pd.DataFrame,
        split: splits.Split,
        window_seconds: float = config.FAN_WINDOW_SECONDS,
        views: dict[int, pd.DataFrame] | None = None,
    ):
        """data is the table of dataset.load_dataset with MEASURE_COLUMNS, split is made from it.

        views gives the six fan tables if they were already computed, indexed by flow ID.
        """
        self.split = split
        self._data = data.set_index("flow_id").sort_index()
        # split.rows is sorted by flow ID as well
        if not np.array_equal(self._data.index.to_numpy(), split.rows["flow_id"].to_numpy()):
            raise ValueError("the split was not made from these flows")
        self._fold = pd.Series(split.rows["fold"].to_numpy(), index=self._data.index)
        if views is None:
            views = fan_views(self._data, self._fold.to_numpy(), window_seconds)
        if set(views) != set(VIEWS) or not all(view.index.equals(self._data.index) for view in views.values()):
            raise ValueError("the fan views were not made from these flows")
        self._fan = views

    def select(self, flow_ids: np.ndarray, view: int = splits.HOLDOUT) -> Subset:
        """Return the given flows as seen in one view. Fold views refuse outer test flows."""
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
        """Return (training, evaluation): the outer test set for view 0, else the validation fold."""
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
    """Read the validated flow files, label and split them, and prepare the six views."""
    data = dataset.load_dataset(archive_path, cache_root, numbers, max_mb, MEASURE_COLUMNS)
    return FlowViews(data, splits.make_split(data, seed), window_seconds)
