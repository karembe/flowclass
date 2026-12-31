"""Our four models and the settings we try."""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import ParameterGrid
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, KBinsDiscretizer, MinMaxScaler, StandardScaler

from flowclass import config

KNN = "knn"
NAIVE_BAYES = "naive_bayes"
RANDOM_FOREST = "random_forest"
MLP = "mlp"
MODELS = (KNN, NAIVE_BAYES, RANDOM_FOREST, MLP)

# We choose the best settings on the five folds, not on the test set
GRIDS = {
    KNN: {"n_neighbors": [1, 3, 5, 11], "weights": ["uniform", "distance"]},
    NAIVE_BAYES: {"encoding": ["scaled", "bins"], "alpha": [0.01, 0.1, 1.0], "fit_prior": [True, False]},
    RANDOM_FOREST: {"min_samples_leaf": [1, 3], "class_weight": [None, "balanced"]},
    MLP: {"hidden_layer_sizes": [(32,), (64, 32)], "alpha": [1e-4, 1e-2]},
}


def settings(name: str) -> list[dict]:
    return list(ParameterGrid(GRIDS[name]))


def _log() -> FunctionTransformer:
    """We use a log because some values are very big."""
    return FunctionTransformer(np.log1p, feature_names_out="one-to-one")


def _naive_bayes_steps(encoding: str) -> list:
    """Naive Bayes needs positive values, so we scale them or cut them into bins."""
    if encoding == "scaled":
        # We limit the test values between 0 and 1
        return [("log", _log()), ("scale", MinMaxScaler(clip=True))]
    if encoding == "bins":
        bins = KBinsDiscretizer(
            n_bins=10, encode="onehot", strategy="quantile", quantile_method="averaged_inverted_cdf",
            subsample=50_000, random_state=config.RANDOM_SEED,
        )
        return [("bins", bins)]
    raise ValueError(f"unknown encoding: {encoding}")


def make_model(name: str, params: dict, jobs: int = 1) -> Pipeline:
    """Create a new model."""
    params = dict(params)
    if name == KNN:
        # k-NN uses distances, so we need the same scale everywhere
        steps = [("log", _log()), ("scale", StandardScaler())]
        classifier = KNeighborsClassifier(**params, n_jobs=jobs)
    elif name == NAIVE_BAYES:
        steps = _naive_bayes_steps(params.pop("encoding"))
        classifier = MultinomialNB(**params)
    elif name == RANDOM_FOREST:
        # No scaling needed for trees
        steps = []
        classifier = RandomForestClassifier(
            **params, n_estimators=200, n_jobs=jobs, random_state=config.RANDOM_SEED
        )
    elif name == MLP:
        steps = [("log", _log()), ("scale", StandardScaler())]
        classifier = MLPClassifier(**params, max_iter=60, random_state=config.RANDOM_SEED)
    else:
        raise ValueError(f"unknown model: {name}")
    return Pipeline([*steps, ("classifier", classifier)])
