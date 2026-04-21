"""Build and tune the classical gibberish-name classifier."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FunctionTransformer, Pipeline
from sklearn.preprocessing import StandardScaler

from features import NameStatsTransformer

ESTIMATORS = ("logreg", "gboost", "rforest")


def _reshape(x):
    if isinstance(x, pd.DataFrame):
        return x.values
    arr = np.asarray(x, dtype=object)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return arr


def build_pipeline(estimator: str = "logreg") -> Pipeline:
    """Union of char n-grams, word n-grams, and handcrafted stats -> classifier."""
    features = ColumnTransformer(
        [
            ("char", TfidfVectorizer(
                analyzer="char_wb", ngram_range=(2, 4), min_df=2,
                sublinear_tf=True, lowercase=True,
            ), 0),
            ("word", TfidfVectorizer(
                analyzer="word", ngram_range=(1, 2), min_df=1,
                sublinear_tf=True, lowercase=True,
            ), 0),
            ("stats", Pipeline([
                ("extract", NameStatsTransformer()),
                ("scale", StandardScaler()),
            ]), 0),
        ],
        sparse_threshold=0.3,
    )

    if estimator == "gboost":
        clf = GradientBoostingClassifier(random_state=42)
    elif estimator == "rforest":
        clf = RandomForestClassifier(
            random_state=42, class_weight="balanced", n_jobs=-1,
        )
    else:
        clf = LogisticRegression(
            max_iter=4000, solver="liblinear",
            class_weight="balanced", random_state=42,
        )

    return Pipeline([
        ("to_frame", FunctionTransformer(_reshape, validate=False)),
        ("features", features),
        ("clf", clf),
    ])


def param_grid(estimator: str = "logreg") -> dict:
    """Wide hyperparameter grid for each estimator."""
    common = {
        "features__char__ngram_range": [(2, 4), (2, 5), (3, 5)],
        "features__char__min_df": [1, 2],
        "features__char__sublinear_tf": [True, False],
        "features__word__ngram_range": [(1, 1), (1, 2)],
    }
    if estimator == "gboost":
        return {
            **common,
            "clf__n_estimators": [150, 300, 500],
            "clf__max_depth": [2, 3, 4],
            "clf__learning_rate": [0.03, 0.05, 0.1],
            "clf__subsample": [0.8, 1.0],
        }
    if estimator == "rforest":
        return {
            **common,
            "clf__n_estimators": [200, 400, 800],
            "clf__max_depth": [None, 12, 24],
            "clf__min_samples_leaf": [1, 2, 4],
            "clf__max_features": ["sqrt", "log2"],
        }
    return {
        **common,
        "clf__C": [0.1, 0.5, 1.0, 4.0, 16.0],
        "clf__penalty": ["l1", "l2"],
    }
