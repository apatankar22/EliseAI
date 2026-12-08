# Research Deep-Dive: Lease Renewal Intelligence

A walkthrough of this repository’s methodology and current results. Figures below are taken from the latest artifacts in `output/` (`metrics.json`, `predictions.csv`, `reason_summary.json`, `reason_predictions_train.csv`) and from `data/resident_database.db` plus the conversation JSON files.

---

## Agenda

1. Repository goals and architecture
2. Data assets and schema-level checks
3. Modeling strategy for renewal prediction (Tasks 1 and 2)
4. Reason categorization for non-renewals (Task 3)
5. Quantitative results and interpretation
6. Risks, limitations, and next steps

---

## 1. What the pipeline does

The project predicts whether a resident will renew, then explains non-renewals in a fixed set of reason categories.

| Task | Path | Role |
|------|------|------|
| Task 1 | `task_1/` | Train the renewal prediction model |
| Task 2 | `task_2/` | Evaluate the model and write test predictions |
| Task 3 | `task_3/` | Categorize non-renewal reasons from conversation text |

Root scripts orchestrate those modules and copy standardized artifacts into `output/`:

- `train_predict.py` runs Task 1, then Task 2.
- `reason_categorize.py` runs Task 3.

Shared feature logic lives in `src/` (`data_loading.py`, `features.py`, `model_common.py`).

---

## 2. Feature design

Twelve numeric features, grouped by source. Missing values are filled with 0 before the model sees them.

| Group | Features | What they capture |
|-------|----------|-------------------|
| Conversation | `conv_num_turns`, `conv_duration_hours`, `conv_user_msg_count`, `conv_contains_price_terms`, `conv_contains_maintenance_terms` | Dialogue length, timing, and whether price or maintenance language appears |
| Maintenance | `mh_total_count`, `mh_days_since_last`, `mh_count_last_30d`, `mh_count_last_90d` | Volume and recency of work orders |
| Offer | `offer_rent`, `offer_term_months`, `offer_is_latest` | Price, term, and whether the row is the latest offer |

Maintenance features approximate operational friction. Offer features capture what the resident was shown. Conversation features turn renewal dialogue into structured signals. The mix is meant to stay interpretable while still using both operations data and chat text.

The renewal model is logistic regression, trained with a leakage-safe split: train residents never appear in the test set.

---

## 3. Data assets

| Source | Contents |
|--------|----------|
| `data/resident_database.db` | Residents, maintenance history, and renewal offers (train and test tables) |
| `data/conversations_train.json` | Renewal chat transcripts for training |
| `data/conversations_test.json` | Renewal chat transcripts for evaluation |

Each conversation record has a `resident_id` and a list of `{role, message, time_sent}` turns, joined to residents on `resident_id`.

### Table sizes

| Table | Rows |
|-------|------|
| `residents_train` | 803 |
| `residents_test` | 197 |
| `maintenance_history_train` | 1,646 |
| `maintenance_history_test` | 402 |
| `renewal_offers_train` | 454 |
| `renewal_offers_test` | 114 |

### ID integrity

| Check | Result |
|-------|--------|
| Train residents | 803 rows, 803 unique `resident_id` |
| Test residents | 197 rows, 197 unique `resident_id` |
| Train/test ID overlap | 0 |

### Conversation length

| Split | Conversations | Avg turns | Median turns | Max turns |
|-------|---------------|-----------|--------------|-----------|
| Train | 803 | 3.82 | 4 | 8 |
| Test | 197 | 3.98 | 4 | 8 |

Transcripts are short. Conversation features are useful, but they do not encode long multi-topic threads.

---

## 4. Renewal prediction (Tasks 1 and 2)

Evaluation uses `output/metrics.json` and `output/predictions.csv`. The test set has 197 residents and the same 12 features used in training (`n_train` = 803).

### Discrimination vs. a random baseline

| Metric | Value |
|--------|-------|
| AUC (model) | 0.6717 |
| AUC (random) | 0.4943 |
| AUC lift | 0.1774 |

Lift over random is well above 0.10. The model ranks renewals better than chance; the feature set is carrying a real signal. AUC measures ranking quality. It does not, by itself, show that probabilities are calibrated or that a 0.5 threshold is the right operating point.

### Test predictions

`predictions.csv` has the required columns (`resident_id`, `unit_number`, `renewal_decision`, `probability_of_renewal`) and 197 rows.

| Predicted decision | Residents | Share |
|--------------------|-----------|-------|
| Renew (1) | 143 | 72.6% |
| Decline (0) | 54 | 27.4% |

Sample of the first rows:

| resident_id | unit_number | probability_of_renewal | renewal_decision |
|-------------|-------------|------------------------|------------------|
| 10004 | 565 | 0.694 | 1 |
| 10006 | 3 | 0.642 | 1 |
| 10007 | 83 | 0.485 | 0 |
| 10013 | 80 | 0.608 | 1 |
| 10014 | 527 | 0.754 | 1 |
| 10020 | 452 | 0.677 | 1 |
| 10031 | 465 | 0.333 | 0 |
| 10034 | 458 | 0.577 | 1 |

### Probability distribution

| Stat | Value |
|------|-------|
| Min | 0.023 |
| 10th percentile | 0.095 |
| 25th percentile | 0.485 |
| Median | 0.597 |
| 75th percentile | 0.692 |
| 90th percentile | 0.766 |
| Max | 0.854 |
| Mean | 0.546 |
| Std. dev. | 0.216 |

Scores span most of the unit interval, with a mass between about 0.5 and 0.8. That spread is usable for ranking. The mean sits near 0.55 while 73% of decisions are renewals, which is what a 0.5 threshold does when many scores cluster just above it.

### Confidence bands

Bands use cut points at 0.2, 0.4, 0.6, and 0.8.

| Probability band | Residents | Predicted renewals | Avg probability |
|------------------|-----------|--------------------|-----------------|
| 0.0–0.2 | 24 | 0 | 0.066 |
| 0.2–0.4 | 10 | 0 | 0.321 |
| 0.4–0.6 | 66 | 46 | 0.525 |
| 0.6–0.8 | 84 | 84 | 0.684 |
| 0.8–1.0 | 13 | 13 | 0.822 |

The tails are decisive: everyone below 0.4 is predicted to decline, and everyone above 0.6 is predicted to renew. The 0.4–0.6 band is the triage zone (66 residents, mixed decisions). Those bands can drive outreach priority, offer review, and QA sampling.

### Readout

- AUC lift of 0.177 over random shows the model is ranking renewals, not guessing.
- Probabilities are spread enough to prioritize residents.
- Confidence bands already map onto an operational split: clear declines, a mixed middle, and clear renewals.

---

## 5. Non-renewal reason categorization (Task 3)

Task 3 maps non-renewal text into one of 10 categories:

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

Mechanics:

1. Pull candidate reason text from user messages, preferring turns that match reason cue words (because, moving, expensive, maintenance, won’t renew, and similar).
2. Embed that text with `thenlper/gte-base`.
3. Train a classifier and report macro-F1 on a validation split.
4. Write row-level predictions and a summary rollup.

### Current category counts

Only two categories appear in the current summary. The other eight have count zero.

| Reason category | Count | Share |
|-----------------|-------|-------|
| Rent / Price Increase / Value | 300 | 79.8% |
| Other / Not Stated | 76 | 20.2% |
| **Total** | **376** | **100%** |

Macro-F1 on validation is **0.603**.

`reason_predictions_train.csv` has 376 rows with `resident_id`, `reason_text`, `reason_category`, and `reason_category_probability`.

Most frequent category: **Rent / Price Increase / Value**. Top keywords from that category in the current summary:

1. lease
2. rent
3. renewing
4. renewing lease
5. just
6. increase
7. rent increase
8. elise
9. honestly
10. high
11. maintenance
12. lease rent
13. thanks
14. renewal
15. hi

Keywords mix real price language (`rent`, `increase`, `high`) with conversational filler (`elise`, `thanks`, `hi`, `just`). That is a sign the extracted snippets still include greeting and agent-name text, not only the reason clause.

Average maintenance count in the last 90 days is slightly higher for Other / Not Stated (0.78) than for Rent / Price Increase / Value (0.66). The gap is small; maintenance volume is not separating these two buckets.

---

## 6. Integrated interpretation

1. **The renewal model is viable.** AUC 0.67 versus about 0.49 for random means the 12 features capture behavioral signal worth using for ranking.
2. **Reasons are actionable but narrow.** In the current run, about 80% of categorized non-renewals land on rent, price, or value. That is a direct input to offer and retention work. Eight of the ten taxonomy labels are unused.
3. **Artifacts are already handoff-ready.** `predictions.csv`, `metrics.json`, `reason_predictions_train.csv`, and `reason_summary.json` are stable CSV/JSON outputs for BI or downstream automation.

### Caveats

- Reason labels are partly heuristic. Cue words and keyword-style supervision come before the classifier, so category purity varies.
- The label set is heavily imbalanced. Rare classes have no mass in this run, so macro-F1 (0.60) is not evidence that all ten categories work.
- AUC is a ranking metric. It does not prove calibration, and a fixed 0.5 cutoff is a policy choice, not an optimized intervention threshold.
- Conversation features come from short chats (median 4 turns). They will miss reasons that never get said in the transcript.

---

## 7. Suggested next experiments

1. **Calibration.** Fit Platt or isotonic calibration and pick thresholds against an outreach budget, using the 0.4–0.6 band as the first place to spend review time.
2. **Error analysis.** Slice mistakes by maintenance intensity, offer rent, and conversation length. The probability bands above are a starting stratification.
3. **Taxonomy QA.** Human-review a sample of each predicted category. Revise extraction so greetings and the name “Elise” stop dominating keywords, and check why eight categories are empty.
4. **Model comparison.** Hold the leakage-safe protocol fixed and compare logistic regression with gradient boosting.
5. **Drift monitoring.** Watch offer rent and conversation vocabulary over time, and retrain when those shift.

---

## 8. Executive summary

- The pipeline joins resident, maintenance, and offer tables with renewal chat transcripts, then emits both a renewal score and a reason category.
- On 197 held-out residents, the renewal model reaches AUC **0.672** against a random baseline of **0.494** (lift **0.177**), with scores spread from 0.02 to 0.85.
- At a 0.5 cutoff, 143 residents are predicted to renew and 54 to decline. Everyone below 0.4 is a predicted decline; everyone above 0.6 is a predicted renewal.
- Of 376 categorized non-renewals, **300 (80%)** are Rent / Price Increase / Value and **76** are Other / Not Stated. Validation macro-F1 is **0.603**.
- Standardized files in `output/` — `predictions.csv`, `metrics.json`, `reason_predictions_train.csv`, `reason_summary.json` — are the handoff for analytics.
