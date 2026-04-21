"""Train, tune, evaluate, and persist the WU gibberish-name classifier."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split

from data_loader import load_dataset
from decision import DecisionThresholds, decide_batch
from model import build_pipeline, param_grid


def evaluate(y_true, y_pred, proba, thresholds: DecisionThresholds) -> dict:
    decisions = decide_batch(proba, thresholds)
    covered = decisions != "MANUAL_REVIEW"
    auto_preds = (decisions == "AUTO_REJECT").astype(int)

    metrics = {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(y_true, y_pred, zero_division=0, digits=4),
        "decision_breakdown": {
            "auto_approve": int((decisions == "AUTO_APPROVE").sum()),
            "auto_reject": int((decisions == "AUTO_REJECT").sum()),
            "manual_review": int((decisions == "MANUAL_REVIEW").sum()),
            "auto_coverage": float(covered.mean()),
        },
    }

    if covered.any():
        metrics["auto_decision_accuracy"] = float(
            (auto_preds[covered] == y_true[covered]).mean()
        )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train WU gibberish-name classifier")
    parser.add_argument(
        "--data",
        default="Beneficiaries classification data_TRAINING.xlsx",
        help="Path to training dataset (.xlsx/.csv/.tsv).",
    )
    parser.add_argument("--name-col", default=None, help="Override name column.")
    parser.add_argument("--label-col", default=None, help="Override label column.")
    parser.add_argument("--estimator", choices=["logreg", "gboost"], default="logreg")
    parser.add_argument("--approve-below", type=float, default=0.20)
    parser.add_argument("--reject-above", type=float, default=0.80)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--cv", type=int, default=5)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--out-dir", default="artifacts")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    names, labels, meta = load_dataset(args.data, args.name_col, args.label_col)
    X_train, X_test, y_train, y_test = train_test_split(
        names.values, labels.values,
        test_size=args.test_size, stratify=labels.values, random_state=42,
    )

    pipeline = build_pipeline(args.estimator)
    grid = param_grid(args.estimator)
    cv = StratifiedKFold(n_splits=args.cv, shuffle=True, random_state=42)

    search = GridSearchCV(
        pipeline, grid, cv=cv, scoring="f1", n_jobs=args.n_jobs, refit=True, verbose=1,
    )
    search.fit(X_train, y_train)

    best_model = search.best_estimator_
    proba_test = best_model.predict_proba(X_test)[:, 1]
    y_pred = (proba_test >= 0.5).astype(int)

    thresholds = DecisionThresholds(args.approve_below, args.reject_above)
    metrics = evaluate(y_test, y_pred, proba_test, thresholds)

    report = {
        "dataset": meta,
        "best_params": search.best_params_,
        "cv_best_f1": float(search.best_score_),
        "thresholds": {
            "approve_below": thresholds.approve_below,
            "reject_above": thresholds.reject_above,
        },
        "test_metrics": {k: v for k, v in metrics.items() if k != "classification_report"},
    }

    model_path = out_dir / "gibberish_name_model.joblib"
    joblib.dump(
        {"pipeline": best_model, "thresholds": thresholds, "meta": meta},
        model_path,
    )
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2))
    (out_dir / "classification_report.txt").write_text(metrics["classification_report"])

    decisions = decide_batch(proba_test, thresholds)
    pd.DataFrame({
        "name": X_test,
        "y_true": y_test,
        "y_pred": y_pred,
        "proba_gibberish": proba_test,
        "decision": decisions,
    }).to_csv(out_dir / "test_predictions.csv", index=False)

    print("=" * 60)
    print(f"Dataset: {meta['rows_used']} usable rows  (source: {meta['source']})")
    print(f"Name column: {meta['name_column']!r}   Label column: {meta['label_column']!r}")
    print(f"Best CV F1:  {search.best_score_:.4f}")
    print(f"Best params: {search.best_params_}")
    print("-" * 60)
    print(f"Precision:   {metrics['precision']:.4f}")
    print(f"Recall:      {metrics['recall']:.4f}")
    print(f"F1-Score:    {metrics['f1_score']:.4f}")
    print(f"Confusion matrix (rows=true, cols=pred):")
    print(np.array(metrics["confusion_matrix"]))
    print("-" * 60)
    db = metrics["decision_breakdown"]
    print(f"Auto-approve: {db['auto_approve']}   "
          f"Auto-reject: {db['auto_reject']}   "
          f"Manual review: {db['manual_review']}   "
          f"Auto coverage: {db['auto_coverage']:.2%}")
    if "auto_decision_accuracy" in metrics:
        print(f"Accuracy on auto-decisions: {metrics['auto_decision_accuracy']:.4f}")
    print("-" * 60)
    print(f"Saved model     -> {model_path}")
    print(f"Saved metrics   -> {out_dir / 'metrics.json'}")
    print(f"Saved report    -> {out_dir / 'classification_report.txt'}")
    print(f"Saved preds     -> {out_dir / 'test_predictions.csv'}")


if __name__ == "__main__":
    main()
