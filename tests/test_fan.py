"""Check the fan views against a slow and obvious implementation, and the loader's guarantees."""

import os
from decimal import localcontext
from time import perf_counter

import numpy as np
import pandas as pd
import pytest

from flowclass import config, dataset, extract, fan, splits

START = "bidirectional_first_seen_ms"
WINDOW_MS = 1000


def random_flows(seed, count=300, addresses=6):
    """Few addresses and coarse times: many repeated contacts, equal times and exact expiries."""
    rng = np.random.default_rng(seed)
    flows = pd.DataFrame({
        "src_ip": [f"10.0.0.{i}" for i in rng.integers(addresses, size=count)],
        "dst_ip": [f"10.0.0.{i}" for i in rng.integers(addresses, size=count)],
        START: 1_421_927_000_000 + rng.integers(60, size=count) * 250,
    })
    return flows, rng.integers(6, size=count)


def naive_view(flows, fold, view, window_ms=WINDOW_MS):
    """For each flow, list the history it may see and count distinct addresses."""
    rows = list(zip(flows.src_ip, flows.dst_ip, flows[START]))
    visible = [f != 0 and f != view for f in fold]
    result = np.full((len(rows), 4), np.nan)
    for i, (source, destination, time) in enumerate(rows):
        if view and not fold[i]:
            continue
        seen = [
            (s, d) for j, (s, d, t) in enumerate(rows)
            if (j == i or visible[j]) and time - window_ms < t <= time
        ]
        result[i] = [
            len({s for s, d in seen if d == source}),
            len({d for s, d in seen if s == source}),
            len({s for s, d in seen if d == destination}),
            len({d for s, d in seen if s == destination}),
        ]
    return pd.DataFrame(result, index=flows.index, columns=list(dataset.FAN_FEATURES))


def views_of(flows, fold, window_seconds=WINDOW_MS / 1000):
    return fan.fan_views(flows, fold, window_seconds)


@pytest.mark.parametrize("seed", range(5))
def test_every_view_matches_the_naive_implementation(seed):
    flows, fold = random_flows(seed)
    views = views_of(flows, fold)
    assert list(views) == list(fan.VIEWS)
    for view, values in views.items():
        pd.testing.assert_frame_equal(values, naive_view(flows, fold, view))
        assert values[fold == 0].isna().all().all() == (view != 0)


def test_window_includes_the_present_and_excludes_exactly_t_ago():
    flows = pd.DataFrame({
        "src_ip": ["a", "a", "a", "a"],
        "dst_ip": ["b", "c", "d", "e"],
        START: [0, 999, 1000, 2000],
    })
    values = views_of(flows, np.ones(4))[0]
    assert values.src_fan_out.tolist() == [1, 2, 2, 1]


def test_default_window_is_sixty_seconds():
    flows = pd.DataFrame({"src_ip": ["a"] * 3, "dst_ip": ["b", "c", "d"], START: [0, 59_999, 60_000]})
    assert fan.fan_views(flows, np.ones(3))[0].src_fan_out.tolist() == [1, 2, 2]


@pytest.mark.parametrize(
    "window_seconds, gap_ms, inside",
    [
        (1.0004, 1000, True),
        (1.0004, 1001, False),
        (0.9996, 999, True),
        (0.9996, 1000, False),
        (0.0004, 0, True),
        (0.0004, 1, False),
        # Exact milliseconds that are not exact in floating point
        (0.007, 7, False),
        (1.001, 1000, True),
        (1.001, 1001, False),
    ],
)
def test_window_is_not_rounded_to_the_nearest_millisecond(window_seconds, gap_ms, inside):
    flows = pd.DataFrame({"src_ip": ["a", "a"], "dst_ip": ["b", "c"], START: [0, gap_ms]})
    values = views_of(flows, np.ones(2), window_seconds)[0]
    assert values.src_fan_out.iloc[1] == (2 if inside else 1)


def test_window_does_not_depend_on_the_decimal_precision_of_the_caller():
    with localcontext() as context:
        context.prec = 7
        assert fan._window_milliseconds(1.0000004) == 1001


def test_equal_times_see_each_other_only_when_visible():
    flows = pd.DataFrame({"src_ip": ["a"] * 4, "dst_ip": ["b", "c", "d", "e"], START: [5] * 4})
    values = views_of(flows, np.array([1, 2, 0, 0]))
    # Both training flows see each other; each test flow sees them and itself, not the other one
    assert values[0].src_fan_out.tolist() == [2, 2, 3, 3]
    # In fold 1 the history is only the flow of fold 2
    assert values[1].src_fan_out.tolist()[:2] == [2, 1]


def test_self_contact_counts_in_both_directions():
    flows = pd.DataFrame({"src_ip": ["a"], "dst_ip": ["a"], START: [0]})
    assert views_of(flows, np.array([0]))[0].iloc[0].tolist() == [1, 1, 1, 1]


def test_row_order_does_not_change_values():
    flows, fold = random_flows(11)
    order = np.random.default_rng(1).permutation(len(flows))
    shuffled = views_of(flows.iloc[order], fold[order])
    for view, values in views_of(flows, fold).items():
        pd.testing.assert_frame_equal(shuffled[view].sort_index(), values)


def test_later_flows_never_change_earlier_values():
    flows, fold = random_flows(12)
    cut = flows[START].median()
    early = (flows[START] <= cut).to_numpy()
    prefix = views_of(flows[early], fold[early])
    for view, values in views_of(flows, fold).items():
        pd.testing.assert_frame_equal(values[early], prefix[view])


@pytest.mark.parametrize("view", fan.VIEWS)
def test_held_out_flows_never_affect_any_other_row(view):
    flows, fold = random_flows(13)
    # Held-out rows of this view: fold k, plus the outer test set which no view may see
    held = (fold == view) | (fold == 0)
    training = ~held
    before = views_of(flows, fold)[view]

    # Insert held-out flows at the same times as existing ones, with old and new addresses
    extra = flows.assign(dst_ip=[f"10.9.{i // 250}.{i % 250}" for i in range(len(flows))])
    extra = pd.concat([extra, flows], ignore_index=True)
    extra.index += len(flows)
    inserted = pd.concat([flows, extra])
    for part in {view, 0}:
        after = views_of(inserted, np.append(fold, np.full(len(extra), part)))[view]
        pd.testing.assert_frame_equal(after.iloc[: len(flows)], before)

    removed = views_of(flows[training], fold[training])[view]
    pd.testing.assert_frame_equal(removed, before[training])

    # Change one held-out flow at a time: all the other rows stay the same
    for row in np.flatnonzero(held)[:10]:
        changed = flows.copy()
        changed.loc[row, ["src_ip", "dst_ip"]] = [flows.dst_ip[row], "10.8.8.8"]
        changed.loc[row, START] = flows[START][training].iloc[row % 7]
        after = views_of(changed, fold)[view]
        pd.testing.assert_frame_equal(after.drop(index=row), before.drop(index=row))


def test_bad_window_and_partitions_are_refused():
    flows, fold = random_flows(14, count=5)
    for window_seconds in (0, -1, np.nan, np.inf):
        with pytest.raises(ValueError, match="window"):
            fan.fan_views(flows, fold, window_seconds)
    with pytest.raises(ValueError, match="partition"):
        fan.fan_views(flows, fold[:-1])
    with pytest.raises(ValueError, match="partition"):
        fan.fan_views(flows, np.full(5, 6))


def test_one_view_of_a_million_flows_is_fast():
    rng = np.random.default_rng(0)
    count = 1_000_000
    source, destination = rng.integers(50_000, size=(2, count))
    start = rng.integers(3_000_000_000, size=count)
    visible = rng.random(count) < 0.8
    began = perf_counter()
    values = fan.fan_counts(source, destination, start, visible, 60_000)
    assert perf_counter() - began < 60
    assert values.shape == (count, 4)


@pytest.fixture(scope="module")
def prepared():
    """A small labelled table with several applications, both scopes and shared connections."""
    rng = np.random.default_rng(3)
    flows, _ = random_flows(3, count=600)
    data = flows.assign(
        flow_id=np.arange(600, dtype=np.uint64) + 2**63,
        group_id=rng.integers(450, size=600),
        application=pd.Categorical(rng.choice(["HTTP", "SSH", "DNS"], 600), categories=dataset.APPLICATIONS),
        scope=rng.choice(dataset.SCOPES, 600),
        label=rng.integers(2, size=600),
    )
    measures = pd.DataFrame(rng.random((600, len(fan.MEASURE_COLUMNS))), columns=list(fan.MEASURE_COLUMNS))
    return pd.concat([data, measures], axis=1).sample(frac=1, random_state=4)


@pytest.fixture(scope="module")
def views(prepared):
    return fan.FlowViews(prepared, splits.make_split(prepared), WINDOW_MS / 1000)


@pytest.mark.parametrize("view", fan.VIEWS)
def test_loader_returns_the_rows_and_fan_columns_of_the_view(prepared, views, view):
    ordered = prepared.sort_values("flow_id", ignore_index=True)
    fold = views.split.rows.fold.to_numpy()
    expected = naive_view(ordered, fold, view).set_axis(ordered.flow_id)
    for application in ("SSH", dataset.POOLED):
        parts = views.load(application, "covered", view)
        for part, ids in zip(parts, views.split.partition(application, "covered", view)):
            assert len(ids) and part.flow_id.tolist() == ids.tolist()
            assert tuple(part.features.columns) == dataset.FEATURE_COLUMNS
            pd.testing.assert_frame_equal(part.features[list(dataset.FAN_FEATURES)], expected.loc[ids])
            truth = ordered.set_index("flow_id").loc[ids]
            pd.testing.assert_frame_equal(
                part.features[list(fan.MEASURE_COLUMNS)], truth[list(fan.MEASURE_COLUMNS)]
            )
            assert part.labels.tolist() == truth.label.tolist()
            assert part.features.index.equals(part.labels.index)


@pytest.mark.parametrize("view", splits.FOLDS)
def test_fold_views_refuse_outer_test_rows(views, view):
    training, test = views.split.partition()
    with pytest.raises(ValueError, match="outer test"):
        views.select(test[:1], view)
    with pytest.raises(ValueError, match="outer test"):
        views.select(np.append(training, test[:1]), view)
    for part in views.load(view=view):
        assert not np.isin(part.flow_id, test).any()


def test_loader_refuses_unknown_requests(prepared, views):
    with pytest.raises(ValueError, match="view"):
        views.select(views.split.partition()[0], 6)
    with pytest.raises(ValueError, match="flow ID"):
        views.select(np.array([1], dtype=np.uint64))
    with pytest.raises(ValueError, match="application"):
        views.load()[1].only("pooled")
    with pytest.raises(ValueError, match="not made from"):
        fan.FlowViews(prepared.iloc[1:], views.split)


@pytest.mark.parametrize("application", ["HTTP", "SSH", "DNS"])
def test_pooled_and_dedicated_models_share_the_covered_holdout(views, application):
    pooled = views.load(dataset.POOLED, "covered")[1].only(application)
    dedicated = views.load(application, "covered")[1]
    assert len(dedicated.flow_id)
    np.testing.assert_array_equal(pooled.flow_id, dedicated.flow_id)
    pd.testing.assert_frame_equal(pooled.features, dedicated.features)
    pd.testing.assert_series_equal(pooled.labels, dedicated.labels)


@pytest.mark.skipif(os.environ.get("FLOWCLASS_REQUIRE_DATA") != "1", reason="private capture required")
def test_real_views_from_two_captures(tmp_path):
    extract.run(config.DATASET_ZIP, tmp_path, [1, 6], max_mb=20)
    views = fan.open_views(cache_root=tmp_path, numbers=[1, 6], max_mb=20)
    training, test = views.load()
    assert len(training.flow_id) + len(test.flow_id) == len(views.split.rows)
    for part in (training, test):
        assert not part.features.isna().any().any()
        assert (part.features[["src_fan_out", "dst_fan_in"]] >= 1).all().all()

    data = dataset.load_dataset(cache_root=tmp_path, numbers=[1, 6], max_mb=20)
    fold = views.split.rows.fold.to_numpy()
    sample = data.sort_values("flow_id", ignore_index=True)
    expected = naive_view(sample, fold, 0, config.FAN_WINDOW_SECONDS * 1000).set_axis(sample.flow_id)
    for part in (training, test):
        pd.testing.assert_frame_equal(part.features[list(dataset.FAN_FEATURES)], expected.loc[part.flow_id])
