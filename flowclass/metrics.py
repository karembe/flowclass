"""Evaluation measures. A measure that does not exist for the given rows is None, never 0."""

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, matthews_corrcoef, roc_auc_score

# Measures that are averaged over the folds
MEASURES = (
    "precision", "recall", "f1", "false_positive_rate", "accuracy", "mcc", "roc_auc", "average_precision",
)


def _ratio(top: int, bottom: int) -> float | None:
    """Divide, or return None when the division is impossible."""
    return float(top / bottom) if bottom else None


def evaluate(labels: np.ndarray, predicted: np.ndarray, scores: np.ndarray) -> dict:
    """Compare the predictions with the truth. 1 means attack. scores is the attack probability."""
    tn, fp, fn, tp = (int(n) for n in confusion_matrix(labels, predicted, labels=[0, 1]).ravel())
    has_attacks, has_benign = tp + fn > 0, tn + fp > 0
    both = has_attacks and has_benign
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        # Without any attack in the rows, F1 says nothing about detection
        "f1": _ratio(2 * tp, 2 * tp + fp + fn) if has_attacks else None,
        "false_positive_rate": _ratio(fp, fp + tn),
        "accuracy": _ratio(tp + tn, tp + tn + fp + fn),
        "mcc": float(matthews_corrcoef(labels, predicted)) if both else None,
        "roc_auc": float(roc_auc_score(labels, scores)) if both else None,
        "average_precision": float(average_precision_score(labels, scores)) if both else None,
    }


def summarise(folds: list[dict]) -> dict:
    """Give the mean and standard deviation of each measure over the folds where it exists."""
    summary = {}
    for name in MEASURES:
        values = [fold[name] for fold in folds if fold[name] is not None]
        summary[name] = {
            "mean": float(np.mean(values)) if values else None,
            "std": float(np.std(values)) if values else None,
            "folds": len(values),
        }
    return summary
