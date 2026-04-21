# WU Beneficiary Gibberish-Name Classifier

Classifies beneficiary names in the **Beneficiaries classification data_TRAINING**
dataset as either *valid* or *gibberish*, then turns the probability into one of
three operational decisions:

| Decision         | Condition                                         |
|------------------|---------------------------------------------------|
| `AUTO_APPROVE`   | `P(gibberish) <= approve_below` (default `0.20`)  |
| `AUTO_REJECT`    | `P(gibberish) >= reject_above`  (default `0.80`)  |
| `MANUAL_REVIEW`  | anything in between                               |

The pipeline combines three feature views and tunes with `GridSearchCV`
(stratified 5-fold, scoring = `f1`):

1. Character n-grams (`char_wb`, 2-4 / 3-5) - catches keyboard mashing patterns.
2. Word n-grams (1-2) - catches "John Doe" style real tokens.
3. Handcrafted stats - length, vowel/consonant/digit ratios, entropy,
   repeated chars, long consonant/vowel runs, token stats.

## Files

| File              | Purpose                                               |
|-------------------|-------------------------------------------------------|
| `features.py`     | Handcrafted feature transformer.                      |
| `data_loader.py`  | Reads xlsx/csv, auto-detects name & label columns.    |
| `model.py`        | Pipeline + hyperparameter grid.                       |
| `decision.py`     | Three-way decision thresholds.                        |
| `train.py`        | End-to-end training, tuning, evaluation, persistence. |
| `predict.py`      | Score new names with a trained model.                 |

## Setup

```bash
pip install -r requirements.txt
```

## Train

Put the dataset file in the project root (default:
`Beneficiaries classification data_TRAINING.xlsx`) and run:

```bash
python train.py \
    --data "Beneficiaries classification data_TRAINING.xlsx" \
    --estimator logreg \
    --approve-below 0.20 \
    --reject-above 0.80
```

Optional overrides: `--name-col`, `--label-col`, `--estimator gboost`,
`--test-size`, `--cv`, `--n-jobs`.

Outputs land in `artifacts/`:

- `gibberish_name_model.joblib`  (pipeline + thresholds + metadata)
- `metrics.json`                 (precision / recall / F1 / confusion matrix / decisions)
- `classification_report.txt`    (per-class detail)
- `test_predictions.csv`         (name, true, pred, proba, decision)

The console prints Precision, Recall, F1, confusion matrix, and the
auto-approve / auto-reject / manual-review split.

## Predict

```bash
# Single name
python predict.py --input "John Smith"

# Batch from a CSV/Excel with a 'name' column
python predict.py --input new_beneficiaries.csv --output artifacts/new_decisions.csv
```

## Tuning the decision mix

Tighten the band for higher automation, widen it for higher safety:

```bash
# More conservative (more manual review, safer auto-decisions)
python train.py --approve-below 0.10 --reject-above 0.90

# More aggressive (fewer manual reviews, higher coverage)
python train.py --approve-below 0.30 --reject-above 0.70
```
