"""Check partition membership, feasibility and scale without fitting any model."""

from itertools import combinations
from time import perf_counter

import numpy as np
import pandas as pd
import pytest

from flowclass import dataset, splits
from tests.test_flow_dataset import flow


def table(*blocks):
    """Each block lists group IDs, one per flow. Repetition creates a shared connection."""
    rows = [
        (group, application, label, scope)
        for application, label, scope, groups in blocks
        for group in groups
    ]
    result = pd.DataFrame(rows, columns=["group_id", "application", "label", "scope"])
    result["flow_id"] = np.arange(len(result), dtype=np.uint64) + 2**63
    return result


def assert_partition(split):
    rows = split.rows
    assert rows.groupby("group_id").fold.nunique().max() == 1
    train, test = map(set, split.partition())
    assert train.isdisjoint(test)
    assert train | test == set(rows.flow_id)
    seen = set()
    for fold in splits.FOLDS:
        fit, validation = map(set, split.partition(fold=fold))
        assert fit | validation == train
        assert fit.isdisjoint(validation)
        assert seen.isdisjoint(validation)
        seen.update(validation)
    assert seen == train


def test_real_connection_across_capture_boundary_and_active_timeout():
    flows = pd.DataFrame([
        flow(1, 0, 120_000), flow(2, 120_001, 120_003, reverse=True), flow(3, 500_000, 500_005),
        *(flow(i, 2, 3, ports=(i, 80)) for i in range(4, 50)),
    ])
    data = dataset.prepare_dataset(flows, pd.DataFrame({"last_timestamp_ms": [120_002]}))
    result = splits.make_split(data)
    assert_partition(result)
    assert result.rows.iloc[:3].fold.nunique() == 1


def test_mixed_group_counts_every_application_and_is_order_invariant():
    # HTTP is always first. A split based solely on this first flow would
    # have no way to see the three SSH attack groups.
    data = table(
        ("HTTP", 0, "covered", range(60)),
        ("SSH", 1, "covered", [0, 1, 2]),
        ("SSH", 0, "covered", range(10, 40)),
        ("OTHER", 0, "later", [1, 20, 30, 32, 32]),
    )
    result = splits.make_split(data)
    assert_partition(result)
    attacks = result.rows[result.rows.label == 1]
    collapsed = data.copy()
    collapsed.loc[collapsed.group_id < 3, ["application", "label"]] = ["HTTP", 0]
    naive = splits.make_split(collapsed)
    assert (naive.rows[naive.rows.group_id < 3].fold > 0).all()
    assert (attacks.fold == 0).sum() == 1
    assert attacks.fold.nunique() == 3
    for seed in (1, 25, 97):
        again = splits.make_split(data.sample(frac=1, random_state=seed))
        for field in ("rows", "ratios", "issues", "eligibility"):
            pd.testing.assert_frame_equal(getattr(result, field), getattr(again, field))


def test_rare_strata_and_impossible_shared_constraints_are_reported():
    data = table(
        ("HTTP", 1, "covered", [1, 1]),
        ("SSH", 1, "covered", [2]),
        ("SSH", 0, "covered", [1, 2]),
        ("HTTP", 0, "covered", range(10, 40)),
    )
    split = splits.make_split(data)
    assert (split.rows[split.rows.group_id.isin([1, 2])].fold != 0).all()
    issues = split.issues.set_index(["application", "label"]).reason
    assert "not testable" in issues["HTTP", 1]
    assert "not testable" in issues["SSH", 1]
    assert "shared" in issues["SSH", 0]


def test_shared_groups_can_prevent_full_fold_coverage():
    # Six singleton strata force all six groups into training. Each pair also
    # shares a stratum, so five folds cannot separate every pair.
    members = [(i,) for i in range(6)] + list(combinations(range(6), 2))
    data = table(*[
        (app, label, scope, groups)
        for (app, scope, label), groups in zip(splits.STRATA, members)
    ])
    result = splits.make_split(data)
    assert_partition(result)
    assert result.rows.fold.ne(0).all()
    assert result.issues.reason.str.contains("limited fold coverage").any()


def test_realised_ratios_count_mixed_groups_once_overall():
    data = table(
        ("HTTP", 0, "covered", [1] * 50 + list(range(2, 22))),
        ("SSH", 1, "covered", [1, 23, 24]),
    )
    split = splits.make_split(data)
    assert (split.rows[split.rows.group_id == 1].fold > 0).all()
    overall = split.ratios[split.ratios.application == "all"].set_index("part")
    for part, mask in [("train", split.rows.fold != 0), ("test", split.rows.fold == 0)]:
        actual = split.rows[mask]
        assert overall.loc[part, "flows"] == len(actual)
        assert overall.loc[part, "groups"] == actual.group_id.nunique()
        assert overall.loc[part, "flow_ratio"] == pytest.approx(len(actual) / len(data))
        assert overall.loc[part, "group_ratio"] == pytest.approx(actual.group_id.nunique() / data.group_id.nunique())
    assert overall.loc["fold_1":, "flow_ratio"].sum() == pytest.approx(1)
    assert overall.loc["fold_1":, "group_ratio"].sum() == pytest.approx(1)


def test_all_singletons_are_stratified_and_every_scope_includes_other():
    data = table(*[
        (app, label, scope, range(i * 100, i * 100 + 13 + i))
        for i, (app, scope, label) in enumerate(splits.STRATA)
    ])
    split = splits.make_split(data)
    assert_partition(split)
    for _, rows in split.rows.groupby(["application", "label", "scope"]):
        train = rows[rows.fold != 0]
        assert abs((rows.fold == 0).sum() - len(rows) / 5) <= 1
        for f in splits.FOLDS:
            assert abs((train.fold == f).sum() - len(train) / 5) <= 1
    for scope in ("covered", "later", "full"):
        expected = data if scope == "full" else data[data.scope == scope]
        train, test = split.partition(scope=scope)
        assert set(train) | set(test) == set(expected.flow_id)
        assert set(test) == set().union(*(split.partition(a, scope)[1] for a in dataset.APPLICATIONS))
        assert len(split.partition("OTHER", scope)[1]) > 0
    assert not split.rows.equals(splits.make_split(data, seed=1).rows)


def test_eligibility_uses_actual_classes_and_names_undefined_metrics():
    data = table(
        ("SSH", 1, "covered", [1, 2, 3]),
        ("SSH", 0, "covered", range(10, 50)),
        ("HTTP", 0, "covered", range(50, 70)),
        ("HTTP", 1, "later", range(70, 90)),
        ("DNS", 1, "covered", [90, 91]),
        ("DNS", 0, "covered", range(100, 130)),
    )
    split = splits.make_split(data)
    eligibility = split.eligibility
    assert len(eligibility) == 9 * 3 * 6
    assert eligibility.loc[("HTTP", "full", 0), "train_both"]
    assert not eligibility.loc[("HTTP", "covered", 0), "train_both"]
    assert not eligibility.loc[("HTTP", "later", 0), "train_both"]
    assert not eligibility.loc[("FTP", "full", 0), "eval_both"]
    assert not eligibility.loc[("FTP", "full", 0), "oof_possible"]
    assert eligibility.loc[("pooled", "covered", 0), "oof_possible"]
    ssh = eligibility.loc[("SSH", "covered")]
    assert ssh.loc[0, "eval_attacks"] == 1 and ssh.loc[0, "train_attacks"] == 2
    assert ssh.oof_possible.all() and ssh.train_both.all()
    assert ssh.loc[0, "trainable_folds"] == splits.FOLDS
    assert ssh.loc[0, "oof_undefined_metrics"] == {}
    assert (~ssh.eval_both).sum() == 3
    for metrics in ssh[~ssh.eval_both].undefined_metrics:
        assert metrics["recall"] == "no attacks" and "roc_auc" in metrics
        assert "accuracy" not in metrics
    for metrics in ssh[~ssh.eval_both].conditional_metrics:
        assert set(metrics) == {"f1", "precision"}
    dns = eligibility.loc[("DNS", "covered")]
    assert not dns.oof_possible.any()
    assert len(dns.loc[0, "trainable_folds"]) == 4
    assert dns[~dns.train_both].iloc[0].undefined_metrics["accuracy"] == "training lacks a class"


def test_evaluation_with_only_attacks_has_no_false_positive_rate():
    split = splits.make_split(table(
        ("HTTP", 1, "covered", range(20)), ("HTTP", 0, "covered", [20, 21, 22]),
        ("SSH", 0, "later", [23]),
    ))
    http = split.eligibility.loc[("HTTP", "covered")]
    for metrics in http[~http.eval_both].undefined_metrics:
        assert metrics["fpr"] == "no benign flows" and "roc_auc" in metrics
        assert "recall" not in metrics


def test_two_million_groups():
    n = 2_000_000
    ids = np.arange(n)
    data = pd.DataFrame({
        "flow_id": ids,
        "group_id": ids,
        "application": pd.Categorical.from_codes(ids % 8, dataset.APPLICATIONS),
        "scope": pd.Categorical.from_codes(ids // 8 % 2, dataset.SCOPES),
        "label": (ids // 16 % 2).astype(np.uint8),
    })
    start = perf_counter()
    result = splits.make_split(data)
    assert perf_counter() - start < 120
    assert result.rows.fold.value_counts().sort_index().tolist() == [400_000] + [320_000] * 5
