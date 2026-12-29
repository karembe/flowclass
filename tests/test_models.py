"""Tests of the models, the measures and the experiments on small invented data."""

import numpy as np
import pandas as pd
import pytest

from flowclass import dataset, experiments, metrics, models
from flowclass.fan import Subset


def make_subset(rows: int, seed: int) -> Subset:
    """Invent flows where the attacks have larger values in half of the features.

    Not in all of them: Multinomial Naive Bayes only sees the proportions between features, so it
    cannot notice a change that is the same everywhere.
    """
    rng = np.random.default_rng(seed)
    labels = (np.arange(rows) % 4 == 0).astype(int)
    values = rng.integers(0, 50, (rows, len(dataset.FEATURE_COLUMNS)))
    values[:, ::2] += labels[:, None] * 200
    table = pd.DataFrame(values.astype(float), columns=list(dataset.FEATURE_COLUMNS))
    applications = pd.Series(np.where(np.arange(rows) % 2, "HTTP", "DNS"))
    return Subset(np.arange(rows), table, pd.Series(labels), applications)


@pytest.mark.parametrize("name, params", [(n, p) for n in models.MODELS for p in models.settings(n)])
def test_every_setting_learns_an_easy_problem(name, params):
    training, evaluation = make_subset(400, 1), make_subset(100, 2)
    scores, seconds = experiments.fit_and_score(name, params, training, evaluation)
    assert scores.min() >= 0 and scores.max() <= 1
    assert experiments.measure(evaluation, scores)["f1"] > 0.95
    assert seconds["fit_seconds"] > 0


def test_naive_bayes_accepts_values_never_seen_in_training():
    training, evaluation = make_subset(400, 1), make_subset(100, 2)
    evaluation.features.iloc[0] = 1e9
    for encoding in ("scaled", "bins"):
        params = {"encoding": encoding, "alpha": 1.0, "fit_prior": True}
        assert np.isfinite(experiments.fit_and_score(models.NAIVE_BAYES, params, training, evaluation)[0]).all()


def test_unknown_names_are_refused():
    with pytest.raises(ValueError):
        models.make_model("svm", {})
    with pytest.raises(ValueError):
        models.make_model(models.NAIVE_BAYES, {"encoding": "other"})


def test_measures_on_a_hand_made_example():
    labels = np.array([1, 1, 1, 0, 0, 0, 0, 0])
    predicted = np.array([1, 1, 0, 1, 0, 0, 0, 0])
    result = metrics.evaluate(labels, predicted, predicted.astype(float))
    assert (result["tp"], result["fp"], result["fn"], result["tn"]) == (2, 1, 1, 4)
    assert result["precision"] == pytest.approx(2 / 3)
    assert result["recall"] == pytest.approx(2 / 3)
    assert result["false_positive_rate"] == pytest.approx(1 / 5)
    assert result["accuracy"] == pytest.approx(6 / 8)


def test_measures_that_do_not_exist_are_none():
    zeros = np.zeros(5, dtype=int)
    result = metrics.evaluate(zeros, zeros, zeros.astype(float))
    assert all(result[name] is None for name in ("precision", "recall", "f1", "roc_auc", "average_precision", "mcc"))
    assert result["false_positive_rate"] == 0
    other = metrics.evaluate(np.ones(5, dtype=int), np.ones(5, dtype=int), np.ones(5))
    summary = metrics.summarise([result, other])
    assert summary["f1"] == {"mean": 1.0, "std": 0.0, "folds": 1}


def test_ablation_groups_are_real_features_and_cover_all_of_them():
    names = [name for group in experiments.ABLATION_GROUPS.values() for name in group]
    assert set(names) == set(dataset.FEATURE_COLUMNS)


def test_the_best_f1_is_chosen_then_the_best_average_precision():
    def candidate(f1, average_precision):
        return {"summary": {"f1": {"mean": f1}, "average_precision": {"mean": average_precision}}}

    options = [candidate(0.5, 0.9), candidate(0.8, 0.6), candidate(0.8, 0.7), candidate(None, None)]
    assert experiments.choose(options) is options[2]
