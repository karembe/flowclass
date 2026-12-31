"""We split the data in 80% training and 20% test, then in five folds."""

from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd

from flowclass import config, dataset

FOLDS = (1, 2, 3, 4, 5)
HOLDOUT = 0
STRATA = tuple(product(dataset.APPLICATIONS, dataset.SCOPES, (0, 1)))
N_STRATA = len(STRATA)
N_PARTITIONS = len(FOLDS) + 1
METRICS = (
    "accuracy", "precision", "recall", "specificity", "fpr", "f1", "balanced_accuracy", "roc_auc", "pr_auc",
)


@dataclass
class Split:
    """The split of the flows, fold 0 is the test set."""

    rows: pd.DataFrame
    ratios: pd.DataFrame
    issues: pd.DataFrame
    eligibility: pd.DataFrame

    def partition(
        self, application: str = dataset.POOLED, scope: str = dataset.FULL, fold: int = HOLDOUT
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the training ids and the evaluation ids."""
        if (application, scope, fold) not in self.eligibility.index:
            raise ValueError("unknown application, scope or fold")
        selected = self.rows
        if application != dataset.POOLED:
            selected = selected[selected.application == application]
        if scope != dataset.FULL:
            selected = selected[selected.scope == scope]
        evaluation = selected.fold == fold
        training = ~evaluation & (selected.fold != HOLDOUT)
        return selected.flow_id[training].to_numpy(), selected.flow_id[evaluation].to_numpy()


def _quotas(need: np.ndarray, minimum: np.ndarray, count: int, rng: np.random.Generator) -> np.ndarray:
    """Choose how many flows go in each part."""
    # We fill the empty parts first
    residual = need - minimum
    left = count - minimum.sum()
    if not left:
        return minimum.astype(int)
    active = residual > 0
    for _ in range(len(need)):
        excess = (residual[active].sum() - left) / active.sum()
        adjusted = np.maximum(residual - excess, 0)
        if np.array_equal(active, adjusted > 0):
            break
        active = adjusted > 0
    seats = np.floor(adjusted).astype(int)
    order = np.lexsort((rng.random(len(need)), seats - adjusted))
    seats[order[: left - seats.sum()]] += 1
    return seats + minimum


def _place(
    groups: np.ndarray, strata: np.ndarray, shares: tuple[float, ...], rng: np.random.Generator
) -> np.ndarray:
    """Put each connection in one part only."""
    parts = len(shares)
    size = np.bincount(groups)
    single = size[groups] == 1
    large = np.flatnonzero(size > 1)
    # We count the flows of each type in each connection
    pairs, weights = np.unique(groups[~single] * N_STRATA + strata[~single], return_counts=True)
    group, key = np.divmod(pairs, N_STRATA)
    offsets = np.searchsorted(group, large)
    support = np.bincount(key, minlength=N_STRATA) + np.bincount(strata[single], minlength=N_STRATA)
    need = np.outer(np.bincount(strata, minlength=N_STRATA), shares)
    occupied = np.zeros_like(need, dtype=bool)
    remaining = support.copy()
    assigned = np.empty(len(size), dtype=np.int8)

    if len(large):
        rarity = np.minimum.reduceat(support[key], offsets)
        order = np.lexsort((rng.random(len(large)), -size[large], rarity))
        ends = np.append(offsets[1:], len(key))
        for i in order:
            segment = slice(offsets[i], ends[i])
            keys = key[segment]
            counts = weights[segment]
            missing = ~occupied[keys]
            if parts == 2 and rarity[i] == 1:
                # If there is only one connection, we keep it for training
                part = 0
            else:
                # We try to put attacks in every part
                urgent = remaining[keys] <= missing.sum(axis=1)
                coverage = missing[urgent].sum(axis=0)
                score = counts @ need[keys]
                best = np.lexsort((rng.random(parts), score, coverage))
                part = best[-1]
            assigned[large[i]] = part
            occupied[keys, part] = True
            remaining[keys] -= 1
            need[keys, part] -= counts

    # We sort first, so the file order changes nothing
    singles = np.flatnonzero(size == 1)
    single_key = np.empty(len(size), dtype=np.int8)
    single_key[groups[single]] = strata[single]
    rng.shuffle(singles)
    singles = singles[np.argsort(single_key[singles], kind="stable")]
    offset = 0
    for key in np.flatnonzero(remaining):
        count = remaining[key]
        missing = ~occupied[key]
        if parts == 2 and support[key] == 1:
            minimum = np.array([1, 0])
        elif count >= missing.sum():
            minimum = missing.astype(int)
        else:
            minimum = np.zeros(parts, dtype=int)
            minimum[rng.choice(np.flatnonzero(missing), count, replace=False)] = 1
        quotas = _quotas(need[key], minimum, count, rng)
        assigned[singles[offset : offset + count]] = np.repeat(np.arange(parts), quotas)
        offset += count
    return assigned[groups]


def _undefined(train_both: bool, benign: int, attacks: int) -> dict[str, str]:
    """Measures that we can't compute."""
    if not train_both or benign + attacks == 0:
        reason = "training lacks a class" if not train_both else "empty evaluation"
        return dict.fromkeys(METRICS, reason)
    missing = {}
    if not attacks:
        missing.update(dict.fromkeys(("recall", "pr_auc"), "no attacks"))
    if not benign:
        missing.update(dict.fromkeys(("specificity", "fpr"), "no benign flows"))
    if not benign or not attacks:
        missing.update(dict.fromkeys(("balanced_accuracy", "roc_auc"), "evaluation lacks a class"))
    return missing


def _eligibility(counts: np.ndarray) -> pd.DataFrame:
    """Check which folds have both classes."""
    cells = counts.reshape(len(dataset.APPLICATIONS), len(dataset.SCOPES), 2, N_PARTITIONS)
    records = []
    for i, application in enumerate((*dataset.APPLICATIONS, dataset.POOLED)):
        by_scope = cells.sum(axis=0) if application == dataset.POOLED else cells[i]
        for j, scope in enumerate((*dataset.SCOPES, dataset.FULL)):
            by_class = by_scope.sum(axis=0) if scope == dataset.FULL else by_scope[j]
            development = by_class[:, 1:].sum(axis=1)
            training = development[:, None] - by_class
            training[:, HOLDOUT] = development
            both = (training > 0).all(axis=0)
            trainable = tuple(f for f in FOLDS if both[f])
            complete = all(both[f] or not by_class[:, f].any() for f in FOLDS) and bool(development.sum())
            for f in (HOLDOUT, *FOLDS):
                benign, attacks = by_class[:, f]
                conditional = {}
                if both[f] and benign + attacks:
                    conditional["precision"] = "undefined if no predicted attacks"
                    if not attacks:
                        conditional["f1"] = "undefined if no predicted attacks"
                records.append({
                    "application": application,
                    "scope": scope,
                    "fold": f,
                    "train_benign": training[0, f],
                    "train_attacks": training[1, f],
                    "eval_benign": benign,
                    "eval_attacks": attacks,
                    "train_both": both[f],
                    "eval_both": benign > 0 and attacks > 0,
                    "trainable_folds": trainable,
                    "oof_possible": complete,
                    "undefined_metrics": _undefined(both[f], benign, attacks),
                    "conditional_metrics": conditional,
                    "oof_undefined_metrics": _undefined(complete, *development),
                })
    return pd.DataFrame(records).set_index(["application", "scope", "fold"]).sort_index()


def _audit(
    groups: np.ndarray, strata: np.ndarray, fold: np.ndarray
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Count what is in each part."""
    def counts(rows):
        cell = strata[rows].astype(np.int16) * N_PARTITIONS + fold[rows]
        return np.bincount(cell, minlength=N_STRATA * N_PARTITIONS).reshape(N_STRATA, N_PARTITIONS)

    flows = counts(slice(None))
    _, unique = np.unique(groups * N_STRATA + strata, return_index=True)
    connections = counts(unique)
    total_flows = np.bincount(fold, minlength=N_PARTITIONS)
    first = np.unique(groups, return_index=True)[1]
    total_groups = np.bincount(fold[first], minlength=N_PARTITIONS)
    ratios, issues = [], []
    for key, n, g in zip((*STRATA, ("all", "all", "all")), [*flows, total_flows], [*connections, total_groups]):
        if not n.sum():
            continue
        if g.sum() == 1:
            issues.append((*key, "one group, holdout not testable"))
        elif not g[0] or not g[1:].sum():
            issues.append((*key, "shared groups prevented holdout coverage"))
        if np.count_nonzero(g[1:]) < min(len(FOLDS), g[1:].sum()):
            issues.append((*key, "shared groups limited fold coverage"))
        for name, nf, ng, base_f, base_g in (
            ("train", n[1:].sum(), g[1:].sum(), n.sum(), g.sum()),
            ("test", n[0], g[0], n.sum(), g.sum()),
            *((f"fold_{f}", n[f], g[f], n[1:].sum(), g[1:].sum()) for f in FOLDS),
        ):
            ratios.append((*key, name, nf, ng, nf / base_f if base_f else None, ng / base_g if base_g else None))
    keys = ["application", "scope", "label"]
    audit = pd.DataFrame(ratios, columns=keys + ["part", "flows", "groups", "flow_ratio", "group_ratio"])
    gaps = pd.DataFrame(issues, columns=keys + ["reason"])
    return audit, gaps, _eligibility(flows)


def _stratum_codes(data: pd.DataFrame) -> np.ndarray:
    """One number for each application, period and label."""
    apps = pd.Categorical(data.application, categories=dataset.APPLICATIONS).codes
    scopes = pd.Categorical(data.scope, categories=dataset.SCOPES).codes
    return (apps * 2 + scopes) * 2 + data.label.to_numpy(dtype=np.int8)


def split_from_rows(rows: pd.DataFrame) -> Split:
    rows = rows.sort_values("flow_id", ignore_index=True)
    groups, _ = pd.factorize(rows.group_id)
    return Split(rows, *_audit(groups, _stratum_codes(rows), rows.fold.to_numpy()))


def make_split(data: pd.DataFrame, seed: int = config.RANDOM_SEED) -> Split:
    """Create the 80/20 split and the five folds."""
    dataset.check_applications(data.application)
    if data.flow_id.isna().any() or not data.flow_id.is_unique or data.group_id.isna().any():
        raise ValueError("expected unique flow IDs and non-missing connection groups")
    if not data.label.isin([0, 1]).all() or not data.scope.isin(dataset.SCOPES).all():
        raise ValueError("expected binary labels and covered/later scopes")
    strata = _stratum_codes(data)
    groups, _ = pd.factorize(data.group_id, sort=True)
    rng = np.random.default_rng(seed)
    train = _place(groups, strata, (0.8, 0.2), rng) == 0
    fold = np.zeros(len(data), dtype=np.int8)
    fold[train] = 1 + _place(groups[train], strata[train], (0.2,) * 5, rng)
    return split_from_rows(data[["flow_id", "group_id", "application", "scope", "label"]].assign(fold=fold))
