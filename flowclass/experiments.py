"""Run the experiments of the project and write the measured results.

Run with:  python -m flowclass.experiments cv         five folds: choose the settings, compare
           python -m flowclass.experiments ablation   five folds: remove one feature group at a time
           python -m flowclass.experiments test       final check on the 20% test set

"cv" and "ablation" never read the test set. "test" uses the settings already chosen by "cv", so
the test set has no influence on any choice.
"""

import argparse
import json
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.exceptions import ConvergenceWarning

from flowclass import build, config, dataset, metrics, models, splits
from flowclass.fan import FlowViews, Subset

CV_RESULTS = config.RESULTS_DIR / "cv_results.json"
ABLATION_RESULTS = config.RESULTS_DIR / "ablation_results.json"
TEST_RESULTS = config.RESULTS_DIR / "test_results.json"
# Scores of each test flow, needed to draw the curves. Too large to commit.
TEST_SCORES = config.CACHE_DIR / "test_scores.parquet"

# ICMP has no attack in the dataset, so no model can be trained for it
APPLICATIONS = ("HTTP", "IMAP", "DNS", "SMTP", "FTP", "SSH")
# The assignment asks for these two models on all the flows together
POOLED_MODELS = (models.NAIVE_BAYES, models.RANDOM_FOREST)
# Scope of the main results: the period where the attacks are annotated
MAIN_SCOPE = "covered"

# Feature groups removed one at a time in the ablation study
ABLATION_GROUPS = {
    "volume": [f"{d}_{m}" for d in ("bidirectional", "src2dst", "dst2src") for m in ("packets", "bytes")],
    "packet_size": [name for name in dataset.STATISTIC_FEATURES if name.endswith("_ps")],
    "timing": [name for name in dataset.FEATURE_COLUMNS if name.endswith("_ms")],
    "tcp_flags": list(dataset.FLAG_FEATURES),
    "fan": list(dataset.FAN_FEATURES),
    # Attack flows often have a smaller minimum size, maybe because of the lab machines: check it alone
    "smallest_packet": [name for name in dataset.STATISTIC_FEATURES if name.endswith("_min_ps")],
}


def fit_and_score(
    name: str, params: dict, training: Subset, evaluation: Subset, jobs: int = 1
) -> tuple[np.ndarray, dict]:
    """Train on one part and return the attack probability of each row of the other part."""
    model = models.make_model(name, params, jobs)
    start = time.perf_counter()
    with warnings.catch_warnings():
        # The number of training rounds of the neural network is limited on purpose
        warnings.simplefilter("ignore", ConvergenceWarning)
        # Some TCP flags are never seen: these constant columns cannot be cut into intervals
        warnings.filterwarnings("ignore", message="Feature .* is constant")
        warnings.filterwarnings("ignore", message="Bins whose width are too small")
        model.fit(training.features, training.labels)
    trained = time.perf_counter()
    scores = model.predict_proba(evaluation.features)[:, 1]
    return scores, {"fit_seconds": trained - start, "predict_seconds": time.perf_counter() - trained}


def measure(evaluation: Subset, scores: np.ndarray) -> dict:
    """Compute the measures. A flow is declared an attack when its probability is above one half."""
    return metrics.evaluate(evaluation.labels.to_numpy(), (scores > 0.5).astype(int), scores)


def usable_folds(views: FlowViews, application: str, scope: str) -> list[int]:
    """List the folds where training has both classes: a model cannot learn from a single one."""
    return list(views.split.eligibility.loc[(application, scope, 1), "trainable_folds"])


def _cv_task(application: str, name: str, params: dict, fold: int, training: Subset, evaluation: Subset) -> dict:
    """Train and measure one model with one group of settings on one fold."""
    scores, _ = fit_and_score(name, params, training, evaluation)
    result = {
        "application": application, "model": name, "params": params, "fold": fold,
        "measures": measure(evaluation, scores),
    }
    if application == dataset.POOLED:
        # Also score the pooled model on each application alone, to compare it with the dedicated ones
        result["by_application"] = {}
        for each in APPLICATIONS:
            rows = (evaluation.applications == each).to_numpy()
            result["by_application"][each] = measure(evaluation.only(each), scores[rows])
    return result


def choose(candidates: list[dict]) -> dict:
    """Keep the settings with the best mean F1, then the best mean average precision."""
    def quality(candidate: dict) -> tuple[float, float]:
        summary = candidate["summary"]
        return tuple(summary[name]["mean"] or 0.0 for name in ("f1", "average_precision"))

    return max(candidates, key=quality)


def run_cv(views: FlowViews, jobs: int, grids: dict | None = None) -> dict:
    """Try every group of settings on the five folds and keep the best one for each model."""
    grids = grids or {name: models.settings(name) for name in models.MODELS}
    tasks = []
    for application in (*APPLICATIONS, dataset.POOLED):
        names = POOLED_MODELS if application == dataset.POOLED else models.MODELS
        for fold in usable_folds(views, application, MAIN_SCOPE):
            training, evaluation = views.load(application, MAIN_SCOPE, fold)
            tasks += [
                delayed(_cv_task)(application, name, params, fold, training, evaluation)
                for name in names
                for params in grids[name]
            ]
    results = Parallel(n_jobs=jobs)(tasks)

    report = {}
    keys = dict.fromkeys((result["application"], result["model"]) for result in results)
    for application, name in keys:
        candidates = []
        for params in grids[name]:
            runs = [r for r in results if (r["application"], r["model"], r["params"]) == (application, name, params)]
            candidate = {"params": params, "summary": metrics.summarise([r["measures"] for r in runs])}
            candidate["folds"] = {str(r["fold"]): r["measures"] for r in runs}
            if application == dataset.POOLED:
                candidate["by_application"] = {
                    each: metrics.summarise([r["by_application"][each] for r in runs]) for each in APPLICATIONS
                }
            candidates.append(candidate)
        best = choose(candidates)
        tried = [{"params": c["params"], "f1": c["summary"]["f1"], "average_precision":
                  c["summary"]["average_precision"]} for c in candidates]
        report.setdefault(application, {})[name] = {**best, "tried": tried}
    return report


def _ablation_task(name: str, params: dict, removed: str, training: Subset, evaluation: Subset) -> dict:
    """Train and measure one model without one group of features."""
    drop = ABLATION_GROUPS.get(removed, [])
    parts = [
        Subset(part.flow_id, part.features.drop(columns=drop), part.labels, part.applications)
        for part in (training, evaluation)
    ]
    return measure(parts[1], fit_and_score(name, params, *parts)[0])


def run_ablation(views: FlowViews, chosen: dict, jobs: int) -> dict:
    """Remove one feature group at a time and measure the loss, on the pooled models."""
    cases = [(name, removed) for name in POOLED_MODELS for removed in ("nothing", *ABLATION_GROUPS)]
    folds = [views.load(dataset.POOLED, MAIN_SCOPE, fold) for fold in splits.FOLDS]
    results = Parallel(n_jobs=jobs)(
        delayed(_ablation_task)(name, chosen[dataset.POOLED][name]["params"], removed, *fold)
        for name, removed in cases
        for fold in folds
    )
    report = {}
    for i, (name, removed) in enumerate(cases):
        runs = results[i * len(folds) : (i + 1) * len(folds)]
        report.setdefault(name, {})[removed] = metrics.summarise(runs)
    return report


def run_test(views: FlowViews, chosen: dict, jobs: int) -> tuple[dict, pd.DataFrame]:
    """Train on the whole 80% with the chosen settings, then measure once on the 20% test set."""
    report, saved = {}, []

    def one(application: str, name: str, scope: str) -> None:
        training, evaluation = views.load(application, scope)
        scores, seconds = fit_and_score(name, chosen[application][name]["params"], training, evaluation, jobs)
        entry = {"measures": measure(evaluation, scores), **seconds, "training_flows": len(training.flow_id)}
        if application == dataset.POOLED:
            entry["by_application"] = {}
            for each in APPLICATIONS:
                rows = (evaluation.applications == each).to_numpy()
                entry["by_application"][each] = measure(evaluation.only(each), scores[rows])
        report.setdefault(scope, {}).setdefault(application, {})[name] = entry
        saved.append(pd.DataFrame({
            "scope": scope, "trained_on": application, "model": name, "flow_id": evaluation.flow_id,
            "application": evaluation.applications.astype(str).to_numpy(),
            "label": evaluation.labels.to_numpy(), "score": scores,
        }))
        print(f"tested {name} trained on {application} ({scope})", flush=True)

    for application in APPLICATIONS:
        for name in models.MODELS:
            one(application, name, MAIN_SCOPE)
    # The two pooled models are also run on all the flows, even after the last annotation
    for scope in (MAIN_SCOPE, dataset.FULL):
        for name in POOLED_MODELS:
            one(dataset.POOLED, name, scope)
    return report, pd.concat(saved, ignore_index=True)


def _write(result: dict, target: Path) -> None:
    """Save the results as readable JSON."""
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=1) + "\n")
    print(f"written: {target}", flush=True)


def main(arguments: list[str] | None = None) -> None:
    """Command line entry point."""
    parser = argparse.ArgumentParser(prog="python -m flowclass.experiments", description=__doc__.splitlines()[0])
    parser.add_argument("step", choices=("cv", "ablation", "test"))
    parser.add_argument("--jobs", type=int, default=4, help="number of processor cores to use (default: 4)")
    options = parser.parse_args(arguments)

    views = build.open_build()
    if options.step == "cv":
        _write(run_cv(views, options.jobs), CV_RESULTS)
        return
    if not CV_RESULTS.exists():
        parser.error("run the cv step first: it chooses the settings")
    chosen = json.loads(CV_RESULTS.read_text())
    if options.step == "ablation":
        _write(run_ablation(views, chosen, options.jobs), ABLATION_RESULTS)
    else:
        report, scores = run_test(views, chosen, options.jobs)
        scores.to_parquet(TEST_SCORES, index=False)
        _write(report, TEST_RESULTS)


if __name__ == "__main__":
    main()
