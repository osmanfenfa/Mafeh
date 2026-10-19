# Mobile-money fraud research prototype

This repository contains a browser application and authenticated JSON API for fairness-aware, explainable fraud review. It trains one model on a **pooled, harmonised dataset** built from two synthetic simulators, PaySim and MoMTSim, and always reports results per source as well as pooled. No real customer data, no Xente data and no Sierra Leone transaction file are used. Demographic attributes in the fairness analysis are **simulated** and are labelled as such everywhere.

## Data sources and use

| Source | Local file | Notes |
|---|---|---|
| PaySim | `data/paysim dataset.csv` | Lopez-Rojas, Elmir & Axelsson (2016); Kaggle "Synthetic Financial Datasets For Fraud Detection" (ealaxi/paysim1). Licence listed as CC BY-SA 4.0 on Kaggle; confirm on the page before redistribution. |
| MoMTSim | `data/synthetic_mobile_money_transaction_dataset.csv` | Azamuke (2024), Mendeley Data v2, DOI 10.17632/zhj366m53p.2, CC BY 4.0. |

## 1. Build the pooled dataset

```powershell
python scripts/build_pooled_dataset.py
```

Creates `data/pooled/`:

| File | Purpose |
|---|---|
| `transactions.csv.gz` | Every valid transaction from both sources in one schema, with a `split` column (train / validation / threshold / test, chronological within each source). |
| `simulated_demographics.csv.gz` | One row per sender account: simulated sex, residence and income band under scenario A (independent) and scenario B (balance-linked). Audit only; never a model input. |
| `group_counts.csv` | Rows, fraud and legitimate counts per split, source and group. |
| `manifest.json` | Source hashes, licences, row accounting, cut-offs, scenario rules, seeds, software versions, git state. |
| `README.md`, `DATA_DICTIONARY.md` | Human-readable summary and column definitions. |

Split roles: **train** fits models; **validation** selects the model and fits isotonic calibration; **threshold** chooses the decision threshold for the final fitted model (no refit) and fits ThresholdOptimizer; **test** is used once for final reporting.

## 2. Train

```powershell
python train.py            # train and evaluate a new version
python train.py --history  # list versions
python train.py --rollback 1
```

Training compares Random Forest, XGBoost, LightGBM, Isolation Forest and a soft-voting ensemble for two tasks (post-transaction review and pre-authorisation), calibrates, sets the threshold, evaluates on the untouched test split (pooled, per source, unseen senders), audits operational and simulated groups, runs offline reweighing and ThresholdOptimizer, computes SHAP and explanation checks, and saves everything under `app/models/pooled/versions/<n>/`. Sample sizes are set in `.env` (`TRAIN_LEGIT_ROWS`, `VALIDATION_ROWS`, `THRESHOLD_ROWS`, `TEST_ROWS`).

## Fairness and explanations

Primary fairness metric: the false-positive-rate gap (legitimate customers flagged more often in some groups). Operational groups are transaction categories; simulated groups are not people. A gap below the 0.1 review cutoff is not proof of fairness. ThresholdOptimizer needs group data at prediction time and is offline only. The live service uses the unmitigated **baseline** by default; a **reweighted** variant (Kamiran-Calders weights on a simulated attribute, no group input needed) can be chosen per request.

SHAP values are contributions to the uncalibrated model score in probability points, with stated methods and an additivity check. They describe the model, not causes or proof of fraud. No staff user study has been conducted.

## 3. Run the application

Configure `.env` with `DATABASE_URL`, a stable `SECRET_KEY`, `API_KEY` and optional admin bootstrap values, then:

```powershell
python run.py
```

API: `/api/health` (open), `/api/schema`, `/api/predict` (JSON; optional `model_variant`, `explain`), `/api/predict/batch` (CSV in harmonised or raw PaySim/MoMTSim columns; optional `?model_variant=`). Responses state the model, version, variant and threshold, and whether the prediction was saved.

## 4. Verify, benchmark and record evidence

```powershell
python -m unittest discover -s tests -v
uvicorn app.main:app --port 8000 --workers 1          # separate terminal, API_KEY set
python scripts/benchmark_api.py --output documentation\api_benchmark.json
python scripts/record_evidence.py                      # test_results.json + evidence_manifest.json
python scripts/build_revised_chapters.py               # regenerate dissertation chapters
```

Exact dependency versions are in `requirements-lock.txt`.

## Important limits

- Both sources are synthetic; results do not establish performance for Sierra Leonean operators or customers.
- Demographic groups are simulated; no real demographic fairness result exists.
- The primary model uses post-transaction balances (post-event review); pre-authorisation is a separate, weaker experiment.
- The F1-chosen threshold is a research choice, not an operator cost policy.
- The load benchmark is a single-machine measurement, not production capacity.
- Human evaluation of explanations, live operator integration and field impact have not been carried out.
