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

Exact dependency versions are in `requirements-lock.txt`.
