# Lease Renewal Prediction + Reason Categorization

Predict **renewal_decision** (accept/decline) from resident data and chat transcripts, and categorize non-renewal reasons using gte-base embeddings and a classifier.

---

## Data

- **SQLite** `data/resident_database.db`:
  - `residents_train` / `residents_test` — resident info (e.g. `resident_id`, `unit_number`, `lease_end_date`)
  - `maintenance_history_train` / `maintenance_history_test` — work orders per resident
  - `renewal_offers_train` / `renewal_offers_test` — offers per unit (`unit`, `rent`, `date_sent`; train has `renewal_decision`)
- **JSON** `data/conversations_train.json`, `data/conversations_test.json` — renewal chat transcripts:
  - Each record: `resident_id`, `conversation` (list of `{role, message, time_sent}`).
  - Join to residents via `resident_id`.

---

## Entrypoints

Two runnable scripts; both accept path arguments and write to `--output_dir`.

### 1. `train_predict.py` — Renewal model

Trains on the train split and writes test predictions CSV.

```bash
python train_predict.py \
  --conversations_train_json data/conversations_train.json \
  --conversations_test_json data/conversations_test.json \
  --db_path data/resident_database.db \
  --output_dir output
```

**Optional:** `--seed 42`, `--text_mode full|pre_decision`, `--threshold 0.5`

**Outputs:** `output/task_1/` (model, artifacts), `output/task_2/` (metrics, predictions); root `train_predict.py` also copies `predictions.csv`, `metrics.json`, `run_config.json` into `output/`.

### 2. `reason_categorize.py` — Reason classifier

Builds non-renewal reason text, gte-base embeddings, classifier; writes category predictions and summary.

```bash
python reason_categorize.py \
  --conversations_train_json data/conversations_train.json \
  --db_path data/resident_database.db \
  --output_dir output
```

**Optional:** `--seed 42`, `--embedding_model thenlper/gte-base`

**Outputs:** `output/task_3/` (reason_predictions_train.csv, reason_summary.json, run_config.json); root `reason_categorize.py` also copies the CSV and summary into `output/`.  
Embedding model cache: `output/task_3/.cache/huggingface` (if `HF_HOME` not set).

---

## Project structure (by task)

| Path | Role |
|------|------|
| **task_1/** — *Build a Renewal Prediction Model* | |
| `task_1/train_model.py` | Entrypoint: load data, build features, train model; saves `output/task_1/model.joblib` and artifacts |
| `task_1/model.py` | Training logic (LogisticRegression) |
| **task_2/** — *Model Evaluation* | |
| `task_2/run_evaluation.py` | Entrypoint: load Task 1 artifacts, run evaluation, write metrics and predictions to `output/task_2/` |
| `task_2/evaluate.py` | Evaluation (AUC vs random), prediction CSV, write helpers |
| **task_3/** — *Reason Categorization* | |
| `task_3/run_reason_categorize.py` | Entrypoint: reason extraction, gte-base, classifier; writes to `output/task_3/` |
| `task_3/reason_categorize.py` | Reason dataset, 10 categories, embeddings, classifier, summary |
| **src/** (shared) | |
| `src/data_loading.py` | JSON/DB load, schema checks, train labels, `text_mode` (full / pre_decision) |
| `src/features.py` | Maintenance, offer, conversation features; final train/test matrix |
| `src/model_common.py` | `FEATURE_COLS`, `get_feature_matrix` (used by task_1 and task_2) |
| **Root** | |
| `train_predict.py` | Runs Task 1 then Task 2; copies predictions/metrics to `output/` |
| `reason_categorize.py` | Runs Task 3; copies reason outputs to `output/` |
| `tests/` | Pytest suite for acceptance criteria (A–G) |

---

## Outputs

- **predictions.csv**  
  Columns: `resident_id`, `unit_number`, `renewal_decision` (0/1), `probability_of_renewal`.  
  One row per test resident; rows sorted by `resident_id` ascending (string sort, stable).

- **reason_predictions_train.csv**  
  Columns: `resident_id`, `reason_text`, `reason_category`, optional `reason_category_probability`.  
  Only non-renewing residents.

- **reason_summary.json**  
  `count_per_category`, `top_20_keywords_per_category`, optional `avg_mh_count_last_90d_by_reason_category`, `macro_f1_val`.

- **run_config.json**  
  All CLI flags, seed, paths (written by both scripts).

- **metrics.json**  
  AUCs, dataset sizes, etc. (renewal pipeline).

---

## Setup and run

```bash
# Virtual env and deps
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Option A: Root scripts (run Task 1+2 or Task 3, copy results to output/)
.venv/bin/python train_predict.py \
  --conversations_train_json data/conversations_train.json \
  --conversations_test_json data/conversations_test.json \
  --db_path data/resident_database.db \
  --output_dir output

.venv/bin/python reason_categorize.py \
  --conversations_train_json data/conversations_train.json \
  --db_path data/resident_database.db \
  --output_dir output

# Option B: Run task folders directly
.venv/bin/python task_1/train_model.py --output_dir output    # Task 1: build model
.venv/bin/python task_2/run_evaluation.py --output_dir output # Task 2: evaluate (requires Task 1)
.venv/bin/python task_3/run_reason_categorize.py --output_dir output  # Task 3: reason categorization
```

---

## Tests (acceptance criteria)

Pytest encodes the full test suite (A–G). Run from repo root:

```bash
.venv/bin/python -m pytest tests/ -v
```

| Group | What’s tested |
|-------|----------------|
| **A** | Data loading: JSON schema (A1), DB tables & unique `resident_id` (A2), binary `renewed` label (A3) |
| **B** | Features: maintenance agg (B1), primary offer (B2), conversation features (B3), final matrix one row per resident (B4) |
| **C** | Leakage: `text_mode=pre_decision` excludes text after first decision cue (C1) |
| **D** | Model: training and valid probs (D1), AUC vs random (D2), determinism (D3) |
| **E** | Predictions CSV: required columns/types and row count (E1), stable sort by `resident_id` (E2) |
| **F** | Reason pipeline: non-renewal extraction (F1), 10 categories (F2), gte-base embeddings (F3), classifier + Macro F1 (F4), output files (F5) |
| **G** | Runtime: renewal pipeline ≤ 10 min (G1), run_config + metrics written (G2) |

F3 (embedding load) is skipped if the model cannot be loaded (e.g. no network).

---

## Reason categories (fixed set)

1. Rent / Price Increase / Value  
2. Relocation / Commute / Job Change  
3. Home Purchase / Different Housing  
4. Unit Condition / Maintenance Issues  
5. Management / Service Experience  
6. Noise / Neighbors / Safety  
7. Amenities / Property Fit  
8. Life Changes (family/roommates)  
9. Financial Hardship (non-rent-specific)  
10. Other / Not Stated  

---

## Requirements

- Python ≥3.9
- `pandas`, `numpy`, `scikit-learn`, `sentence-transformers` (see `requirements.txt`); `pytest` for tests.
