"""Train, tune, evaluate, and persist the WU gibberish-name classifier.

Supports:
- Classical sklearn pipeline (logreg / gboost / rforest) with GridSearchCV
  or RandomizedSearchCV over a wide hyperparameter grid.
- Deep learning path: character-level BiLSTM with hyperparameter search.
- `both` mode: trains classical + deep, compares on the held-out test set,
  and persists the winner (plus the loser for auditability).
"""

from __future__ import annotations

import argparse
import json
import random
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
    roc_auc_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    train_test_split,
)

from data_loader import load_dataset
from decision import DecisionThresholds, decide_batch
from model import ESTIMATORS, build_pipeline, param_grid


def evaluate(y_true, y_pred, proba, thresholds: DecisionThresholds) -> dict:
    decisions = decide_batch(proba, thresholds)
    covered = decisions != "MANUAL_REVIEW"
    auto_preds = (decisions == "AUTO_REJECT").astype(int)

    metrics = {
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1_score": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, proba)) if len(set(y_true)) > 1 else float("nan"),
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


def _print_metrics(tag: str, metrics: dict) -> None:
    print(f"\n=== {tag} ===")
    print(f"Precision:   {metrics['precision']:.4f}")
    print(f"Recall:      {metrics['recall']:.4f}")
    print(f"F1-Score:    {metrics['f1_score']:.4f}")
    print(f"ROC-AUC:     {metrics['roc_auc']:.4f}")
    print("Confusion matrix (rows=true, cols=pred):")
    print(np.array(metrics["confusion_matrix"]))
    db = metrics["decision_breakdown"]
    print(f"Auto-approve: {db['auto_approve']}   "
          f"Auto-reject: {db['auto_reject']}   "
          f"Manual review: {db['manual_review']}   "
          f"Auto coverage: {db['auto_coverage']:.2%}")
    if "auto_decision_accuracy" in metrics:
        print(f"Accuracy on auto-decisions: {metrics['auto_decision_accuracy']:.4f}")


def train_classical(X_train, y_train, estimator: str, cv: int, n_jobs: int, search: str, n_iter: int):
    pipe = build_pipeline(estimator)
    grid = param_grid(estimator)
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=42)
    if search == "grid":
        cv_search = GridSearchCV(pipe, grid, cv=skf, scoring="f1", n_jobs=n_jobs, refit=True, verbose=1)
    else:
        cv_search = RandomizedSearchCV(
            pipe, grid, n_iter=n_iter, cv=skf, scoring="f1",
            n_jobs=n_jobs, refit=True, verbose=1, random_state=42,
        )
    cv_search.fit(X_train, y_train)
    return cv_search.best_estimator_, cv_search.best_params_, float(cv_search.best_score_)


def train_deep(X_train, y_train, n_trials: int, seed: int = 42):
    """Small hyperparameter search for the BiLSTM, using a validation split each trial."""
    from deep_model import DeepHyperParams, DeepNameClassifier, random_hp_search_space

    random.seed(seed)
    search_space = random_hp_search_space()
    trials = random.sample(search_space, min(n_trials, len(search_space)))

    best_clf, best_hp, best_val = None, None, -1.0
    for i, hp in enumerate(trials, 1):
        print(f"\n[deep trial {i}/{len(trials)}] {hp}")
        clf = DeepNameClassifier(hp=hp).fit(X_train, y_train)
        if clf.best_val_f1 > best_val:
            best_val, best_clf, best_hp = clf.best_val_f1, clf, hp
            print(f"  -> new best val_f1={best_val:.4f}")
    return best_clf, best_hp, best_val


def main() -> None:
    parser = argparse.ArgumentParser(description="Train WU gibberish-name classifier")
    parser.add_argument("--data", default="Beneficiaries classification data_TRAINING.xlsx")
    parser.add_argument("--name-col", default=None)
    parser.add_argument("--label-col", default=None)
    parser.add_argument(
        "--mode", choices=["classical", "deep", "both"], default="both",
        help="Which model family to train. 'both' trains both and keeps the better one.",
    )
    parser.add_argument("--estimator", choices=list(ESTIMATORS), default="logreg")
    parser.add_argument("--search", choices=["grid", "random"], default="random")
    parser.add_argument("--n-iter", type=int, default=40, help="Iterations for RandomizedSearchCV.")
    parser.add_argument("--deep-trials", type=int, default=6, help="BiLSTM HP-search trials.")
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
    thresholds = DecisionThresholds(args.approve_below, args.reject_above)

    candidates = []

    if args.mode in {"classical", "both"}:
        print(f"\n>>> Training classical pipeline ({args.estimator}, {args.search} search)")
        clf, best_params, cv_f1 = train_classical(
            X_train, y_train, args.estimator, args.cv, args.n_jobs,
            args.search, args.n_iter,
        )
        proba = clf.predict_proba(X_test)[:, 1]
        metrics = evaluate(y_test, (proba >= 0.5).astype(int), proba, thresholds)
        _print_metrics(f"Classical ({args.estimator})", metrics)
        candidates.append({
            "name": f"classical-{args.estimator}",
            "model": clf, "kind": "sklearn",
            "best_params": best_params, "cv_f1": cv_f1,
            "metrics": metrics, "proba": proba,
        })

    if args.mode in {"deep", "both"}:
        print(f"\n>>> Training deep BiLSTM ({args.deep_trials} HP trials)")
        clf, best_hp, val_f1 = train_deep(X_train, y_train, args.deep_trials)
        proba = clf.predict_proba(X_test)[:, 1]
        metrics = evaluate(y_test, (proba >= 0.5).astype(int), proba, thresholds)
        _print_metrics("Deep BiLSTM", metrics)
        candidates.append({
            "name": "deep-bilstm",
            "model": clf, "kind": "deep",
            "best_params": best_hp.__dict__, "cv_f1": val_f1,
            "metrics": metrics, "proba": proba,
        })

    candidates.sort(key=lambda c: c["metrics"]["f1_score"], reverse=True)
    winner = candidates[0]
    print(f"\n>>> Winner: {winner['name']}  (test F1={winner['metrics']['f1_score']:.4f})")

    model_path = out_dir / "gibberish_name_model.joblib"
    joblib.dump(
        {
            "pipeline": winner["model"],
            "kind": winner["kind"],
            "thresholds": thresholds,
            "meta": meta,
            "winner": winner["name"],
            "best_params": winner["best_params"],
        },
        model_path,
    )

    report = {
        "dataset": meta,
        "mode": args.mode,
        "winner": winner["name"],
        "thresholds": {
            "approve_below": thresholds.approve_below,
            "reject_above": thresholds.reject_above,
        },
        "candidates": [
            {
                "name": c["name"],
                "cv_f1": c["cv_f1"],
                "best_params": c["best_params"],
                "test_metrics": {
                    k: v for k, v in c["metrics"].items() if k != "classification_report"
                },
            }
            for c in candidates
        ],
    }
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2, default=str))
    (out_dir / "classification_report.txt").write_text(
        winner["metrics"]["classification_report"]
    )

    decisions = decide_batch(winner["proba"], thresholds)
    pd.DataFrame({
        "name": X_test,
        "y_true": y_test,
        "y_pred": (winner["proba"] >= 0.5).astype(int),
        "proba_gibberish": winner["proba"],
        "decision": decisions,
    }).to_csv(out_dir / "test_predictions.csv", index=False)

    print("-" * 60)
    print(f"Saved model     -> {model_path}")
    print(f"Saved metrics   -> {out_dir / 'metrics.json'}")
    print(f"Saved report    -> {out_dir / 'classification_report.txt'}")
    print(f"Saved preds     -> {out_dir / 'test_predictions.csv'}")


if __name__ == "__main__":
    main()
