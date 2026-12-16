# Design and Implementation of a Fairness Aware and Explainable Fraud Detection Platform for Mobile Money in Sierra Leone

This repository contains a browser application and authenticated JSON API for fairness-aware, explainable fraud review. It trains one model on a **pooled, harmonised dataset** built from two synthetic simulators, PaySim and MoMTSim, and always reports results per source as well as pooled.

## Data sources and use

| Source | Local file |
|---|---|
| PaySim | `data/paysim dataset.csv` |
| MoMTSim | `data/synthetic_mobile_money_transaction_dataset.csv` |

## 1. Build the pooled dataset

```powershell
python scripts/build_pooled_dataset.py
```

Creates `data/pooled/`:

<<<<<<< Updated upstream
=======
| File | Purpose |
|---|---|
| `transactions.csv.gz` | Every valid transaction from both sources in one schema, with a `split` column (train / validation / threshold / test, chronological within each source). |
| `simulated_demographics.csv.gz` | One row per sender account: simulated sex, residence and income band under scenario A (independent), scenario B (balance-linked) and scenario C (transfer-reliance-linked). Audit only; never a model input. |
| `group_counts.csv` | Rows, fraud and legitimate counts per split, source and group. |
| `manifest.json` | Source hashes, licences, row accounting, cut-offs, scenario rules, seeds, software versions, git state. |
| `README.md`, `DATA_DICTIONARY.md` | Human-readable summary and column definitions. |

>>>>>>> Stashed changes
Split roles: **train** fits models; **validation** selects the model and fits isotonic calibration; **threshold** chooses the decision threshold for the final fitted model (no refit) and fits ThresholdOptimizer; **test** is used once for final reporting.

## 2. Train

```powershell
python train.py            # train and evaluate a new version
python train.py --history  # list versions
python train.py --rollback 1
```

Training compares Random Forest, XGBoost, LightGBM, Isolation Forest and a soft-voting ensemble for two tasks (post-transaction review and pre-authorisation), calibrates, sets the threshold, evaluates on the untouched test split (pooled, per source, unseen senders), audits operational and simulated groups, runs offline reweighing and ThresholdOptimizer, computes SHAP and explanation checks, and saves everything under `app/models/pooled/versions/<n>/`. Sample sizes are set in `.env` (`TRAIN_LEGIT_ROWS`, `VALIDATION_ROWS`, `THRESHOLD_ROWS`, `TEST_ROWS`).

## Fairness and explanations

Primary fairness metric: the false-positive-rate gap (legitimate customers flagged more often in some groups). Operational groups are transaction categories; simulated groups are not people.

## 3. Run the application

Configure `.env` with `DATABASE_URL`, a stable `SECRET_KEY`, `API_KEY` and optional admin bootstrap values, then:

```powershell
python run.py
```

<<<<<<< Updated upstream
=======
API: `/api/health` (open), `/api/schema`, `/api/predict` (JSON; optional `model_variant`, `explain`), `/api/predict/batch` (CSV in harmonised or raw PaySim/MoMTSim columns; optional `?model_variant=`). Responses state the model, version, variant and threshold, and whether the prediction was saved.

Request bounds: every `/api/*` call except `/api/health` needs `Authorization: Bearer <API_KEY>` and is rate limited per client (token bucket, `API_RATE_LIMIT_PER_MINUTE`, default 600, burst `API_RATE_BURST` 60; a batch upload costs `BATCH_RATE_COST` 20). Over the limit returns 429 with `Retry-After`. The limiter is in memory, so with several workers each keeps its own buckets. JSON bodies over `MAX_JSON_BYTES` (16 KB) and CSV uploads over `MAX_BATCH_BYTES` (10 MB) or `MAX_BATCH_ROWS` (5,000) are refused. Balances may be negative (overdrawn MoMTSim accounts); amounts may not.

## 4. Verify, benchmark and record evidence

```powershell
python -m unittest discover -s tests -v
uvicorn app.main:app --port 8000 --workers 1          # separate terminal, API_KEY set
python scripts/benchmark_api.py --output documentation\api_benchmark.json   # server started with API_RATE_LIMIT_PER_MINUTE=0
python scripts/replay_pipeline.py --output documentation\pipeline_replay.json # chronological replay of test transactions
python scripts/record_evidence.py                      # test_results.json + evidence_manifest.json
python scripts/build_revised_chapters.py               # regenerate dissertation chapters
```

>>>>>>> Stashed changes
Exact dependency versions are in `requirements-lock.txt`.
