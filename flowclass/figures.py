"""Draw the figures of the report and check where the false alarms come from.

Run with:  python -m flowclass.figures      (after the three steps of flowclass.experiments)
"""

import json

import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_auc_score, roc_curve

from flowclass import config, dataset, experiments, models

FIGURES_DIR = config.RESULTS_DIR / "figures"
ERROR_RESULTS = config.RESULTS_DIR / "error_analysis.json"

NAMES = {
    models.KNN: "k-NN",
    models.NAIVE_BAYES: "Naive Bayes",
    models.RANDOM_FOREST: "Random Forest",
    models.MLP: "MLP",
}
# One colour and one line style per model, the same in every figure and readable in black and white
STYLES = {
    models.KNN: ("#2a78d6", "-"),
    models.NAIVE_BAYES: ("#eb6834", "--"),
    models.RANDOM_FOREST: ("#1baf7a", "-"),
    models.MLP: ("#4a3aa7", ":"),
}
# The applications with enough attacks in the test set to draw a useful curve
CURVE_APPLICATIONS = ("HTTP", "FTP", "SMTP", dataset.POOLED)
TITLES = {dataset.POOLED: "All traffic together"}


def _clean(axis) -> None:
    """Keep only what helps to read the figure."""
    axis.spines[["top", "right"]].set_visible(False)
    axis.spines[["left", "bottom"]].set_color("#c2c2c2")
    axis.grid(color="#e7e7e7", linewidth=0.6)
    axis.set_axisbelow(True)
    axis.tick_params(colors="#666666", labelsize=8)


def draw_curves(scores: pd.DataFrame, kind: str) -> None:
    """Draw the ROC or the precision-recall curves, one panel per application."""
    figure, axes = plt.subplots(2, 2, figsize=(7.2, 6.2), layout="constrained")
    for axis, application in zip(axes.flat, CURVE_APPLICATIONS):
        for name, (colour, line) in STYLES.items():
            rows = scores[(scores["trained_on"] == application) & (scores["model"] == name)]
            if rows.empty:
                continue
            if kind == "roc":
                x, y, _ = roc_curve(rows["label"], rows["score"])
            else:
                y, x, _ = precision_recall_curve(rows["label"], rows["score"])
            # Steps: when many flows share one score, a straight line would show results nobody can get
            axis.plot(
                x, y, color=colour, linestyle=line, linewidth=2, label=NAMES[name], drawstyle="steps-post"
            )
        if kind == "roc":
            # An IDS must stay at very few false alarms: a log scale shows that part of the curve
            axis.set_xscale("log")
            axis.set_xlim(1e-4, 1)
        axis.set_ylim(0, 1.02)
        axis.set_title(TITLES.get(application, application), fontsize=10, loc="left")
        axis.set_xlabel("False positive rate (log scale)" if kind == "roc" else "Recall", fontsize=8)
        axis.set_ylabel("Recall" if kind == "roc" else "Precision", fontsize=8)
        _clean(axis)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    figure.legend(handles, labels, loc="outside lower center", ncols=4, frameon=False, fontsize=9)
    figure.savefig(FIGURES_DIR / f"{kind}_curves.png", dpi=200)
    plt.close(figure)


def draw_ablation(ablation: dict) -> None:
    """Show the F1 score left after removing each feature group."""
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 2.9), layout="constrained", sharey=True)
    for axis, (name, removed) in zip(axes, ablation.items()):
        groups = list(removed)[::-1]
        values = [removed[group]["f1"]["mean"] for group in groups]
        spread = [removed[group]["f1"]["std"] for group in groups]
        bars = axis.barh([group.replace("_", " ") for group in groups], values, height=0.6, color=STYLES[name][0])
        axis.errorbar(values, range(len(groups)), xerr=spread, fmt="none", ecolor="#191919", elinewidth=1)
        axis.bar_label(bars, [f"{value:.3f}" for value in values], padding=9, fontsize=8, color="#191919")
        axis.set_xlim(0, 1.1)
        axis.set_title(f"{NAMES[name]}, all traffic", fontsize=10, loc="left")
        axis.set_xlabel("Mean F1 on the five folds", fontsize=8)
        _clean(axis)
        axis.grid(axis="y", visible=False)
    axes[0].set_ylabel("Features removed", fontsize=8)
    figure.savefig(FIGURES_DIR / "ablation.png", dpi=200)
    plt.close(figure)


def explain_errors(scores: pd.DataFrame, flows: pd.DataFrame) -> dict:
    """Study the errors separately for normal machines and for the attacker network.

    flows gives the text column unlabelled_attacker, empty for normal machines. A flow of the attacker
    network that is not in TRAIN.gt counts as normal, but it may be a real attack nobody wrote down.
    attacker_roc_auc is computed on the attacker network only: 0.5 means that the model recognises the
    machine and nothing else, 1 means that it separates the listed attacks from the other flows.
    """
    joined = scores.merge(flows, on="flow_id", how="left", validate="many_to_one")
    unlisted = (joined["label"] == 0) & (joined["unlabelled_attacker"] != "")
    joined = joined.assign(unlisted=unlisted, alarm=joined["score"] > 0.5)
    report = {}
    for (application, name), rows in joined.groupby(["trained_on", "model"]):
        normal = rows[(rows["label"] == 0) & ~rows["unlisted"]]
        attacker = rows[(rows["label"] == 1) | rows["unlisted"]]
        both = attacker["label"].nunique() == 2
        report.setdefault(application, {})[name] = {
            "normal_machine_flows": len(normal),
            "normal_machine_false_alarms": int(normal["alarm"].sum()),
            "unlisted_attacker_flows": int(rows["unlisted"].sum()),
            "unlisted_attacker_false_alarms": int((rows["unlisted"] & rows["alarm"]).sum()),
            "attacker_roc_auc": float(roc_auc_score(attacker["label"], attacker["score"])) if both else None,
        }
    return report


def main() -> None:
    """Command line entry point."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    scores = pd.read_parquet(experiments.TEST_SCORES)
    scores = scores[scores["scope"] == experiments.MAIN_SCOPE]
    draw_curves(scores, "roc")
    draw_curves(scores, "precision_recall")
    draw_ablation(json.loads(experiments.ABLATION_RESULTS.read_text()))
    flows = pd.read_parquet(config.CACHE_DIR / "flows.parquet", columns=["flow_id", "unlabelled_attacker"])
    ERROR_RESULTS.write_text(json.dumps(explain_errors(scores, flows), indent=1) + "\n")
    print(f"written: {FIGURES_DIR} and {ERROR_RESULTS}")


if __name__ == "__main__":
    main()
