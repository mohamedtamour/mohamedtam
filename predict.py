"""Score new beneficiary names with the trained model (classical or deep)."""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from decision import decide_batch


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict gibberish/decision for names")
    parser.add_argument("--model", default="artifacts/gibberish_name_model.joblib")
    parser.add_argument("--input", required=True, help="CSV/Excel with a name column, or a single name string.")
    parser.add_argument("--name-col", default="name")
    parser.add_argument("--output", default="artifacts/predictions.csv")
    args = parser.parse_args()

    bundle = joblib.load(args.model)
    model = bundle["pipeline"]
    thresholds = bundle["thresholds"]

    src = Path(args.input)
    if src.exists():
        df = pd.read_excel(src) if src.suffix.lower() in {".xls", ".xlsx"} else pd.read_csv(src)
        names = df[args.name_col].fillna("").astype(str).values
    else:
        names = [args.input]
        df = pd.DataFrame({args.name_col: names})

    proba = model.predict_proba(names)[:, 1]
    df["proba_gibberish"] = proba
    df["decision"] = decide_batch(proba, thresholds)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.output, index=False)
    print(df.to_string(index=False))
    print(f"\nSaved -> {args.output}")


if __name__ == "__main__":
    main()
