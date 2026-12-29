"""The four classifiers of the project, each with its preprocessing and the settings we try.

Every model is a scikit-learn Pipeline. The preprocessing is inside the pipeline, so it is always
learned from the training rows only, never from the rows used to test.
"""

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

# Settings tried for each model. The best one is chosen on the five folds, never on the test set.
GRIDS = {
    KNN: {"n_neighbors": [1, 3, 5, 11], "weights": ["uniform", "distance"]},
    NAIVE_BAYES: {"encoding": ["scaled", "bins"], "alpha": [0.01, 0.1, 1.0], "fit_prior": [True, False]},
    RANDOM_FOREST: {"min_samples_leaf": [1, 3], "class_weight": [None, "balanced"]},
    MLP: {"hidden_layer_sizes": [(32,), (64, 32)], "alpha": [1e-4, 1e-2]},
}


def settings(name: str) -> list[dict]:
    """List all the combinations of settings to try for one model."""
    return list(ParameterGrid(GRIDS[name]))


def _log() -> FunctionTransformer:
    """Reduce the very large values: a few flows have millions of bytes, most have a few thousand."""
    return FunctionTransformer(np.log1p, feature_names_out="one-to-one")


def _naive_bayes_steps(encoding: str) -> list:
    """Prepare the features for Multinomial Naive Bayes, which refuses negative values.

    "scaled" puts each feature between 0 and 1. "bins" cuts each feature into 10 intervals and
    uses one 0/1 column per interval, which is closer to the counts this model was made for.
    """
    if encoding == "scaled":
        # clip: a test value larger than all the training values stays at 1
        return [("log", _log()), ("scale", MinMaxScaler(clip=True))]
    if encoding == "bins":
        # The intervals are learned from at most 50,000 rows to stay fast
        bins = KBinsDiscretizer(
            n_bins=10, encode="onehot", strategy="quantile", quantile_method="averaged_inverted_cdf",
            subsample=50_000, random_state=config.RANDOM_SEED,
        )
        return [("bins", bins)]
    raise ValueError(f"unknown encoding: {encoding}")


def make_model(name: str, params: dict, jobs: int = 1) -> Pipeline:
    """Create a new, untrained model. jobs is the number of processor cores it may use."""
    params = dict(params)
    if name == KNN:
        # k-NN compares distances, so all the features need the same scale
        steps = [("log", _log()), ("scale", StandardScaler())]
        classifier = KNeighborsClassifier(**params, n_jobs=jobs)
    elif name == NAIVE_BAYES:
        steps = _naive_bayes_steps(params.pop("encoding"))
        classifier = MultinomialNB(**params)
    elif name == RANDOM_FOREST:
        # Trees only compare values with a threshold: no scaling needed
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
