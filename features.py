"""Handcrafted features for gibberish-name detection."""

from __future__ import annotations

import math
import re
from collections import Counter

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin

VOWELS = set("aeiouAEIOU")
LETTERS = re.compile(r"[A-Za-z]")
DIGITS = re.compile(r"\d")
SPECIALS = re.compile(r"[^A-Za-z0-9\s]")
REPEAT_3 = re.compile(r"(.)\1{2,}")
CONSONANT_RUN = re.compile(r"[bcdfghjklmnpqrstvwxyzBCDFGHJKLMNPQRSTVWXYZ]{4,}")
VOWEL_RUN = re.compile(r"[aeiouAEIOU]{3,}")


def _shannon_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = Counter(text)
    length = len(text)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())


def _token_features(name: str) -> dict:
    name = "" if name is None else str(name)
    stripped = name.strip()
    length = len(stripped)
    letters = LETTERS.findall(stripped)
    letter_count = len(letters)
    vowel_count = sum(1 for ch in stripped if ch in VOWELS)
    digit_count = len(DIGITS.findall(stripped))
    special_count = len(SPECIALS.findall(stripped))
    tokens = stripped.split()
    token_lens = [len(t) for t in tokens] or [0]

    return {
        "length": length,
        "token_count": len(tokens),
        "avg_token_len": float(np.mean(token_lens)),
        "max_token_len": max(token_lens),
        "min_token_len": min(token_lens),
        "letter_ratio": letter_count / length if length else 0.0,
        "digit_ratio": digit_count / length if length else 0.0,
        "special_ratio": special_count / length if length else 0.0,
        "vowel_ratio": vowel_count / letter_count if letter_count else 0.0,
        "consonant_ratio": (letter_count - vowel_count) / letter_count if letter_count else 0.0,
        "uppercase_ratio": sum(1 for c in stripped if c.isupper()) / letter_count if letter_count else 0.0,
        "unique_char_ratio": len(set(stripped.lower())) / length if length else 0.0,
        "entropy": _shannon_entropy(stripped.lower()),
        "has_repeat_3": int(bool(REPEAT_3.search(stripped))),
        "long_consonant_run": int(bool(CONSONANT_RUN.search(stripped))),
        "long_vowel_run": int(bool(VOWEL_RUN.search(stripped))),
        "starts_digit": int(bool(stripped[:1].isdigit())) if stripped else 0,
        "all_caps": int(stripped.isupper()) if stripped else 0,
        "all_lower": int(stripped.islower()) if stripped else 0,
    }


FEATURE_NAMES = list(_token_features("sample").keys())


class NameStatsTransformer(BaseEstimator, TransformerMixin):
    """Emit handcrafted statistical features for every name."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        rows = [list(_token_features(x).values()) for x in X]
        return np.asarray(rows, dtype=float)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(FEATURE_NAMES, dtype=object)
