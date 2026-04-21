"""Build and tune the gibberish-name classifier."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FunctionTransformer, Pipeline
from sklearn.preprocessing import StandardScaler

from features import NameStatsTransformer


def _as_text(x):
    return x


def build_pipeline(estimator: str = "logreg") -> Pipeline:
    """Union of char n-grams, word n-grams, and handcrafted stats -> classifier."""
    char_vec = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 4),
        min_df=2,
        sublinear_tf=True,
        lowercase=True,
    )
    word_vec = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=1,
        sublinear_tf=True,
        lowercase=True,
    )

    features = ColumnTransformer(
        [
            ("char", char_vec, 0),
            ("word", word_vec, 0),
            ("stats", Pipeline([("extract", NameStatsTransformer()), ("scale", StandardScaler())]), 0),
        ],
        sparse_threshold=0.3,
    )

    if estimator == "gboost":
        clf = GradientBoostingClassifier(random_state=42)
    else:
        clf = LogisticRegression(
            max_iter=2000,
            solver="liblinear",
            class_weight="balanced",
            random_state=42,
        )

    return Pipeline(
        [
            ("to_frame", FunctionTransformer(_reshape, validate=False)),
            ("features", features),
            ("clf", clf),
        ]
    )


def _reshape(x):
    import numpy as np
    import pandas as pd

    if isinstance(x, pd.DataFrame):
        return x.values
    arr = np.asarray(x, dtype=object)
    if arr.ndim == 1:
        arr = arr.reshape(-1, 1)
    return arr


def param_grid(estimator: str = "logreg") -> dict:
    if estimator == "gboost":
        return {
            "features__char__ngram_range": [(2, 4), (2, 5)],
            "features__char__min_df": [1, 2],
            "clf__n_estimators": [150, 300],
            "clf__max_depth": [2, 3],
            "clf__learning_rate": [0.05, 0.1],
        }
    return {
        "features__char__ngram_range": [(2, 4), (3, 5)],
        "features__char__min_df": [1, 2],
        "features__word__ngram_range": [(1, 1), (1, 2)],
        "clf__C": [0.25, 1.0, 4.0, 16.0],
        "clf__penalty": ["l1", "l2"],
    }
