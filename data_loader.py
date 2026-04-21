"""Load the WU beneficiaries training file and auto-detect its columns."""

from __future__ import annotations

import re
from pathlib import Path

import pandas as pd

NAME_KEYS = ("name", "beneficiary", "full_name", "fullname", "recipient")
LABEL_KEYS = ("label", "class", "target", "gibberish", "is_gibberish", "flag", "status")
POSITIVE_TOKENS = {"gibberish", "invalid", "bad", "reject", "rejected", "fail", "1", "true", "yes", "y"}
NEGATIVE_TOKENS = {"valid", "good", "approve", "approved", "real", "0", "false", "no", "n", "ok"}


def _read_any(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix in {".tsv", ".txt"}:
        return pd.read_csv(path, sep="\t")
    for reader in (pd.read_excel, pd.read_csv):
        try:
            return reader(path)
        except Exception:
            continue
    raise ValueError(f"Unsupported file format: {path}")


def _score_column(name: str, keys: tuple[str, ...]) -> int:
    norm = re.sub(r"[^a-z]", "", name.lower())
    return max((len(k) if k in norm else 0) for k in keys)


def _detect(df: pd.DataFrame, keys: tuple[str, ...], fallback_dtype=None) -> str | None:
    best, best_score = None, 0
    for col in df.columns:
        score = _score_column(str(col), keys)
        if score > best_score:
            best, best_score = col, score
    if best:
        return best
    if fallback_dtype is not None:
        for col in df.columns:
            if df[col].dtype == fallback_dtype:
                return col
    return None


def _normalize_label(value) -> int | None:
    if pd.isna(value):
        return None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return int(value != 0)
    token = str(value).strip().lower()
    if token in POSITIVE_TOKENS:
        return 1
    if token in NEGATIVE_TOKENS:
        return 0
    return None


def load_dataset(
    path: str | Path,
    name_column: str | None = None,
    label_column: str | None = None,
) -> tuple[pd.Series, pd.Series, dict]:
    path = Path(path)
    df = _read_any(path)

    name_column = name_column or _detect(df, NAME_KEYS, fallback_dtype="object")
    label_column = label_column or _detect(df, LABEL_KEYS)
    if name_column is None or label_column is None:
        raise ValueError(
            f"Could not detect name/label columns. Columns found: {list(df.columns)}"
        )

    names = df[name_column].fillna("").astype(str)
    labels = df[label_column].map(_normalize_label)
    mask = labels.notna() & names.str.strip().ne("")
    names, labels = names[mask].reset_index(drop=True), labels[mask].astype(int).reset_index(drop=True)

    meta = {
        "source": str(path),
        "name_column": name_column,
        "label_column": label_column,
        "rows_total": int(len(df)),
        "rows_used": int(len(names)),
        "class_balance": labels.value_counts().to_dict(),
    }
    return names, labels, meta
