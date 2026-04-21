# WU Beneficiary Gibberish-Name Classifier

Classifies beneficiary names in the **Beneficiaries classification data_TRAINING**
dataset as either *valid* or *gibberish*, then turns the probability into one of
three operational decisions:

| Decision         | Condition                                         |
|------------------|---------------------------------------------------|
| `AUTO_APPROVE`   | `P(gibberish) <= approve_below` (default `0.20`)  |
| `AUTO_REJECT`    | `P(gibberish) >= reject_above`  (default `0.80`)  |
| `MANUAL_REVIEW`  | anything in between                               |

Two model families are supported; the training script can train both and
automatically keep the one with the higher test F1:

1. **Classical** sklearn pipeline - char n-grams (2-5) + word n-grams (1-2) +
   handcrafted stats (length, vowel/consonant/digit ratios, entropy, repeated
   chars, long consonant/vowel runs, token stats) feeding a `LogisticRegression`,
   `GradientBoostingClassifier`, or `RandomForestClassifier`, tuned with
   `GridSearchCV` or `RandomizedSearchCV` (stratified 5-fold, scoring = F1).
2. **Deep** character-level BiLSTM (PyTorch) with embedding + 1-2 stacked
   bidirectional LSTM layers + mean-pool + MLP head, trained with class-
   balanced BCE loss, early stopping, gradient clipping, `AdamW`, and
   `ReduceLROnPlateau`. A small hyperparameter search covers embedding size,
   hidden size, layer count, dropout, and learning rate.

## Files

| File              | Purpose                                                                |
|-------------------|------------------------------------------------------------------------|
| `features.py`     | Handcrafted feature transformer.                                       |
| `data_loader.py`  | Reads xlsx/csv, auto-detects name & label columns.                     |
| `model.py`        | Classical sklearn pipeline + wide hyperparameter grid.                 |
| `deep_model.py`   | PyTorch char-BiLSTM + hyperparameter search space.                     |
| `decision.py`     | Three-way decision thresholds.                                         |
| `train.py`        | End-to-end training, tuning, evaluation, comparison, persistence.      |
| `predict.py`      | Score new names with the trained model (classical or deep).           |

## Setup

```bash
pip install -r requirements.txt
```

## Train

Put the dataset in the project root (default:
`Beneficiaries classification data_TRAINING.xlsx`). Default mode trains both
families and keeps the winner:

```bash
python train.py \
    --data "Beneficiaries classification data_TRAINING.xlsx" \
    --mode both \
    --estimator logreg \
    --search random --n-iter 40 \
    --deep-trials 6 \
    --approve-below 0.20 --reject-above 0.80
```

Train only one family:

```bash
python train.py --mode classical --estimator gboost --search grid
python train.py --mode deep --deep-trials 10
```

Useful overrides: `--name-col`, `--label-col`, `--estimator {logreg,gboost,rforest}`,
`--search {grid,random}`, `--n-iter`, `--cv`, `--n-jobs`, `--test-size`.

Outputs in `artifacts/`:

- `gibberish_name_model.joblib`  - winning model + thresholds + metadata
- `metrics.json`                  - per-candidate precision / recall / F1 / ROC-AUC / confusion matrix / decision split
- `classification_report.txt`     - per-class detail for the winner
- `test_predictions.csv`          - name, true, pred, proba, decision

The console prints precision, recall, F1, ROC-AUC, the confusion matrix, and
the auto-approve / auto-reject / manual-review split for each candidate plus
the winner.

## Predict

```bash
# Single name
python predict.py --input "John Smith"

# Batch from a CSV/Excel
python predict.py --input new_beneficiaries.csv --output artifacts/new_decisions.csv
```

## Tuning the decision mix

Tighten the band for higher automation, widen it for higher safety:

```bash
# Conservative - more manual reviews, safer auto-decisions
python train.py --approve-below 0.10 --reject-above 0.90

# Aggressive - fewer manual reviews, higher coverage
python train.py --approve-below 0.30 --reject-above 0.70
```
