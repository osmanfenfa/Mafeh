# Fairness-Aware Machine Learning Platform for Mobile Money Fraud Detection

A research MVP demonstrating a fraud detection pipeline for mobile money transactions that is
simultaneously **accurate**, **fairness-aware**, and **explainable**:

- **Fraud detection** — a Random Forest classifier (scikit-learn) trained on the CSV dataset(s) in `data/`.
- **Fairness evaluation** — Fairlearn measures demographic parity, equal opportunity, and equalized
  odds across dataset-appropriate sensitive subgroups, flagging possible bias.
- **Explainable AI** — SHAP explains both global model behaviour and individual predictions.
- **Web-based deployment** — a single FastAPI + Jinja2 application serves prediction, results, and
  dashboard pages; training itself is a CLI step (`python train.py`), not a web action.

## Multi-schema dataset support

`data/` can hold CSVs from more than one source. A single model can only fit one feature space, so
rather than forcing everything into one schema, `python train.py` **groups every CSV in `data/` by
its detected schema and trains one model per group** — every usable dataset genuinely gets used.
Files that don't match a supported schema (an unlabeled holdout, a pre-engineered duplicate of
another file, ...) are reported and skipped rather than blocking the run.

| Schema | Columns | Sensitive attributes |
|---|---|---|
| `mobile_money` | `transaction_id, customer_id, amount, transaction_type, location, device_type, transaction_time, previous_transactions, customer_age, gender, is_fraud` | `gender`, `location` |
| `paysim` | `step, type, amount, nameOrig, oldbalanceOrg, newbalanceOrig, nameDest, oldbalanceDest, newbalanceDest, isFraud` | `type`, `counterparty_type` (derived) |
| `xente` | `TransactionId, BatchId, AccountId, SubscriptionId, CustomerId, CurrencyCode, CountryCode, ProviderId, ProductId, ProductCategory, ChannelId, Amount, Value, TransactionStartTime, PricingStrategy, FraudResult` | `ProviderId`, `ChannelId` (derived) |
| `sl_mobile_money` | `transaction_id, step, day, hour, ..., provider, transaction_type, amount_sle, channel, device_type, sender_age, sender_gender, province, district, ..., isFraud` | `sender_gender`, `province` |

[PaySim](https://www.kaggle.com/datasets/ealaxi/paysim1) and the Xente/Zindi Uganda dataset have no
demographic fields, so fairness there is evaluated across transaction-channel proxy groups instead
of fabricating gender/location data that doesn't exist in the source. The Sierra Leone synthetic
dataset does carry real demographic fields, so it gets genuine gender/location fairness evaluation.

Each schema's model and reports are stored separately under `app/models/<schema_name>/`, so nothing
is overwritten when multiple schemas are trained in the same run. The schema whose training set has
the most rows becomes the "active" model the web app serves (`app/models/active_schema.json`
records which one) — every trained model still remains on disk for reference.

## Model versioning & rollback

Every `python train.py` run creates a new numbered version for each schema instead of overwriting
the last one (`app/models/<schema_name>/versions/<n>/`), and only switches the web app over to it
once every artifact has been written successfully. Past versions stay on disk so you can compare
accuracy/fairness across retrains or undo a bad one:

```powershell
python train.py --history               # every trained version, all schemas
python train.py --history paysim        # ...just one schema
python train.py --rollback paysim 2     # make version 2 current again
```

`/results` shows a "Model History" table under any schema with more than one trained version.

## Project Structure

```
namso/
├── app/
│   ├── main.py            # FastAPI app: routes for predict/results/dashboard/login + JSON API
│   ├── config.py          # Settings loaded from .env; per-schema model paths; auth settings
│   ├── auth.py             # Password hashing, session helpers, API key check (two roles: admin, viewer)
│   ├── database.py        # PostgreSQL (Supabase): prediction history + users table
│   ├── fairness.py        # Fairlearn-based bias evaluation
│   ├── explain.py         # SHAP-based explainability (global + per-prediction)
│   ├── schemas.py         # Pydantic response models
│   ├── utils.py           # Dataset schema registry + preprocessing/pipeline + schema grouping
│   ├── models/
│   │   ├── train.py       # Training pipeline for one schema (sampling), persists a new version per run
│   │   ├── predict.py     # Loads the active schema's current version, scores a transaction (auto-refreshes if retrained)
│   │   ├── active_schema.json          # Which schema the web app currently serves (generated)
│   │   └── <schema_name>/current_version.json, versions/<n>/saved_model.pkl+metrics.json+fairness_report.json+shap_report.json+training_summary.json  (generated)
│   ├── templates/         # Jinja2 HTML templates (incl. login.html)
│   └── static/            # CSS + JS (Chart.js dashboard)
├── data/
│   └── *.csv               # Every CSV placed here is used to train a model (see above)
├── train.py                 # CLI: python train.py -- groups data/*.csv by schema and trains each
├── manage_users.py          # CLI: create/list/delete login accounts (no web UI, on purpose)
├── run.py                   # Starts the web app
├── requirements.txt
├── .env / .env.example
└── README.md
```

## Setup

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env    # then fill in DATABASE_URL (see below)
```

## Database (Supabase / PostgreSQL)

Prediction history is stored in PostgreSQL. To use Supabase:

1. Create a project at [supabase.com](https://supabase.com) (or use an existing one).
2. Copy its connection string (Project Settings → Database → Connection string → URI), e.g.
   `postgresql://postgres:[YOUR-PASSWORD]@db.[PROJECT-REF].supabase.co:5432/postgres`.
3. Paste it into `.env` as `DATABASE_URL`.

The `predictions` table is created automatically on first startup if it doesn't exist. If
`DATABASE_URL` is left blank, the app still runs — training and prediction work normally, only
prediction-history logging (Results' "latest prediction" fallback and the Dashboard's history
table) is disabled, with a banner noting this.

## Train the model(s)

Training is a CLI step, not a web upload. Put one or more CSVs directly under `data/`, then run:

```powershell
python train.py
```

For each detected schema, this trains a Random Forest classifier (concatenating every CSV of that
schema into one training run), evaluates accuracy/precision/recall/F1, runs the Fairlearn fairness
audit, computes global SHAP feature importance, and saves everything under
`app/models/<schema_name>/`. Very large CSVs (millions of rows, e.g. the PaySim dataset) are
stratified-sampled down to `MAX_TRAINING_ROWS` first — every fraud row is kept, legitimate rows are
randomly sampled to fill the remaining quota. Files that match no supported schema are printed and
skipped, not treated as an error.

The schema with the most training rows is set as "active" for the web app. Re-run `python train.py`
any time you add/replace a dataset in `data/`; if the web app is already running, it picks up the
newly trained model automatically on the next prediction (no restart needed).

## Run the web app

```powershell
python run.py
```

Then open http://127.0.0.1:8000

## Usage flow

1. **Train** (CLI) — `python train.py`, as above.
2. **Predict** (`/predict`) — submit a single transaction (the form adapts to whichever schema the
   active model was trained on) to get a Fraud/Legitimate prediction, a confidence score, and a
   per-transaction SHAP explanation.
3. **Results** (`/results`) — view the latest prediction plus model/fairness/explainability reports.
4. **Dashboard** (`/dashboard`) — aggregate stats and charts (fraud vs legitimate, top SHAP features,
   prediction history).

## JSON API (system integration)

For a mobile money company's own transaction-processing system to call directly, rather than only
the HTML form:

| Endpoint | Purpose |
|---|---|
| `GET /api/health` | Liveness/readiness check: `{"status", "model_trained", "active_schema", "db_configured"}` |
| `GET /api/schema` | The active model's field definitions, so a caller can build its integration without hardcoding names |
| `POST /api/predict` | Score one transaction. JSON body: `{field_name: value, ...}` per `GET /api/schema`. Returns `{"schema", "prediction", "confidence", "fraud_probability", "top_features"}` |
| `POST /api/predict/batch` | Score many transactions at once. Multipart CSV upload (`file`), capped at `MAX_BATCH_ROWS` (default 5000) rows per request. Accepts either the simplified field names from `GET /api/schema` or the original dataset's raw column names. No per-row SHAP (would dominate runtime on a large batch) — use `/api/predict` when you need that. |

```powershell
curl -X POST http://127.0.0.1:8000/api/predict -H "Authorization: Bearer $API_KEY" -H "Content-Type: application/json" -d "{\"amount\": 181.0, \"type\": \"TRANSFER\", \"oldbalanceOrg\": 181.0, \"newbalanceOrig\": 0, \"oldbalanceDest\": 0, \"newbalanceDest\": 0, \"counterparty_type\": \"Customer\", \"hour_of_day\": 3}"
```

Every prediction made through the API (single or batch) is logged to the same `predictions` table
that powers `/dashboard`'s history, alongside ones made through the web form.

## Authentication

Nothing is open by default. Two separate mechanisms, for two different kinds of caller:

- **Browser (human) login** — session cookie, two roles: `admin` (can view everything and submit
  predictions) and `viewer` (read-only: `/results`, `/dashboard`, but `/predict` is blocked). Every
  page redirects to `/login` if you're not signed in.
- **API (machine) calls** — a static bearer token, since a backend system can't do a cookie login
  flow. Set `API_KEY` in `.env`, then send `Authorization: Bearer <API_KEY>` on `/api/schema`,
  `/api/predict`, and `/api/predict/batch`. `GET /api/health` stays open for load balancers/monitoring.
  Leaving `API_KEY` blank disables the API entirely (503) rather than leaving it open.

There is deliberately no web UI for creating accounts — that's its own attack surface for a
privilege-bearing action. Manage accounts with the CLI instead:

```powershell
python manage_users.py create alice admin        # prompts for a password (hidden input)
python manage_users.py create bob viewer
python manage_users.py list
python manage_users.py delete bob
```

Or set `ADMIN_USERNAME` / `ADMIN_PASSWORD` in `.env` to bootstrap the very first admin account
automatically on startup (only when no users exist yet — safe to leave those variables in `.env`
afterward, they're ignored once any account exists).

Also set `SECRET_KEY` in `.env` (a long random value) so login sessions survive a server restart —
left blank, a random key is generated each startup and everyone is logged out when the server
restarts.

## Research alignment

This implementation demonstrates the research contribution: *"A fairness-aware machine learning
platform that detects mobile money fraud while reducing algorithmic bias and improving
transparency through explainable AI."* Concretely:

1. **Fraud detection capability** — Random Forest classifier with accuracy/precision/recall/F1.
2. **Fairness evaluation** — Fairlearn demographic parity, equal opportunity, equalized odds.
3. **Bias awareness** — automatic bias flag against a configurable threshold (`FAIRNESS_THRESHOLD`).
4. **Explainable predictions** — SHAP feature attribution, both global and per-transaction.
5. **Web-based deployment** — FastAPI + Jinja2 for prediction/results/dashboard, runnable locally
   with `python run.py`.
