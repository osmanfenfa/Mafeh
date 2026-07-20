"""
FastAPI application entrypoint.

Serves prediction, results, and dashboard pages (behind a browser login --
see app/auth.py), plus a small JSON API (/api/*, behind a bearer API key)
for programmatic integration. Model training is not a web action -- run
`python train.py` from the project root to train (or retrain) the model
directly from the CSV datasets in data/. See app/models/train.py and the
root train.py CLI. Manage login accounts with `python manage_users.py`.
"""
from __future__ import annotations

import json
import logging

import pandas as pd
from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.middleware.sessions import SessionMiddleware

from app import auth, database
from app.config import settings
from app.models.predict import load_active_schema, predict_batch, predict_transaction
from app.utils import DatasetSchema, pretty_name

logger = logging.getLogger("fraud_platform")
app = FastAPI(title=settings.APP_NAME)

app.add_middleware(SessionMiddleware, secret_key=settings.SECRET_KEY, max_age=settings.SESSION_MAX_AGE_SECONDS)
app.mount("/static", StaticFiles(directory=str(settings.STATIC_DIR)), name="static")
templates = Jinja2Templates(directory=str(settings.TEMPLATES_DIR))
templates.env.filters["pretty"] = pretty_name


@app.on_event("startup")
def on_startup() -> None:
    if settings.SECRET_KEY_WAS_GENERATED:
        logger.warning(
            "SECRET_KEY not set in .env -- a random one was generated, so every "
            "restart will log everyone out. Set SECRET_KEY for stable sessions."
        )
    try:
        database.init_db()
        if settings.ADMIN_USERNAME and settings.ADMIN_PASSWORD and not database.list_users():
            database.create_user(settings.ADMIN_USERNAME, auth.hash_password(settings.ADMIN_PASSWORD), "admin")
            logger.info("Bootstrapped initial admin user '%s' from .env.", settings.ADMIN_USERNAME)
    except database.DatabaseUnavailableError as exc:
        logger.warning("Database unavailable at startup -- prediction history AND login are disabled: %s", exc)


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def _model_is_trained() -> bool:
    active_name = settings.get_active_schema_name()
    return active_name is not None and settings.is_trained(active_name)


def _load_all_training_summaries() -> dict[str, dict]:
    """The *current* version's training summary for every trained schema
    (see train.py), not just the active one -- so /results and /dashboard
    can show all of them."""
    summaries: dict[str, dict] = {}
    for schema_name in settings.list_trained_schemas():
        path = settings.training_summary_path(schema_name)
        if path.exists():
            summaries[schema_name] = json.loads(path.read_text())
    # Largest training set first (matches how train.py picks the active model).
    return dict(sorted(summaries.items(), key=lambda kv: kv[1].get("dataset_rows_used", 0), reverse=True))


def _load_version_history(schema_name: str) -> list[dict]:
    """Every trained version of one schema, newest first, so /results can
    show accuracy/fairness across retrains and which one is currently live
    (train.py --rollback can restore an older one)."""
    current = settings.get_current_version(schema_name)
    history = []
    for version in reversed(settings.list_versions(schema_name)):
        path = settings.training_summary_path(schema_name, version=version)
        if not path.exists():
            continue
        summary = json.loads(path.read_text())
        summary["is_current"] = version == current
        history.append(summary)
    return history


def _validate_and_build_input(schema: DatasetSchema, raw: dict) -> tuple[dict, list[str]]:
    """Check submitted fields against schema.input_fields and coerce them
    into the dict predict_transaction() expects. `raw` can be form data
    (HTML /predict) or a parsed JSON body (POST /api/predict) -- both
    support .get(name, default), which is all this needs. Returns
    (input_data, problems); problems is empty on success."""
    input_data: dict = {}
    problems: list[str] = []
    for field in schema.input_fields:
        raw_value = raw.get(field["name"], "")
        raw_value = "" if raw_value is None else str(raw_value).strip()
        if field.get("required") and not raw_value:
            problems.append(field["label"])
            continue
        if field["type"] == "number" and raw_value:
            try:
                float(raw_value)
            except ValueError:
                problems.append(f"{field['label']} must be a number")
                continue
        input_data[field["name"]] = raw_value or field.get("default", "")
    return input_data, problems


def _save_prediction_record(schema_name: str, input_data: dict, result: dict) -> None:
    reference_id = input_data.get("transaction_id") or input_data.get("reference_id") or None
    try:
        amount = float(input_data.get("amount") or 0)
    except (TypeError, ValueError):
        amount = None
    try:
        database.save_prediction(
            {
                "schema_name": schema_name,
                "reference_id": reference_id,
                "amount": amount,
                "input_data": input_data,
                "prediction": result["prediction"],
                "confidence": result["confidence"],
                "fraud_probability": result["fraud_probability"],
            }
        )
    except database.DatabaseUnavailableError as exc:
        logger.warning("Could not save prediction history: %s", exc)


def _require_login(request: Request) -> "tuple[dict | None, RedirectResponse | None]":
    """For HTML pages: returns (user, None) if logged in, or (None, redirect)
    if not -- callers do `user, redirect = _require_login(request); if
    redirect: return redirect`. A redirect (not a raised 401) so the browser
    lands on a login form instead of a bare JSON error."""
    user = auth.get_current_user(request)
    if user is None:
        return None, RedirectResponse(url=f"/login?next={request.url.path}", status_code=303)
    return user, None


def _base_context(request: Request) -> dict:
    return {
        "request": request,
        "app_name": settings.APP_NAME,
        "model_trained": _model_is_trained(),
        "db_configured": bool(settings.DATABASE_URL),
        "user": auth.get_current_user(request),
    }


# --------------------------------------------------------------------------
# Login
# --------------------------------------------------------------------------
@app.get("/login", response_class=HTMLResponse)
def login_page(request: Request):
    if auth.get_current_user(request) is not None:
        return RedirectResponse(url="/", status_code=303)
    return templates.TemplateResponse(
        request, "login.html", {"request": request, "app_name": settings.APP_NAME, "error": None}
    )


@app.post("/login", response_class=HTMLResponse)
async def login_submit(request: Request):
    form = await request.form()
    username = str(form.get("username", "")).strip()
    password = str(form.get("password", ""))

    error = None
    user = None
    try:
        user = auth.verify_login(username, password)
    except database.DatabaseUnavailableError:
        error = "Login is not available right now (database not configured)."
    if user is None and error is None:
        error = "Invalid username or password."

    if error:
        return templates.TemplateResponse(
            request,
            "login.html",
            {"request": request, "app_name": settings.APP_NAME, "error": error},
            status_code=400,
        )

    auth.login_user(request, user)
    next_url = request.query_params.get("next") or "/"
    return RedirectResponse(url=next_url, status_code=303)


@app.post("/logout")
def logout(request: Request):
    auth.logout_user(request)
    return RedirectResponse(url="/login", status_code=303)


# --------------------------------------------------------------------------
# Pages (all require login; /predict's POST additionally requires the
# "admin" role -- "viewer" accounts are read-only)
# --------------------------------------------------------------------------
@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    _, redirect = _require_login(request)
    if redirect:
        return redirect
    return templates.TemplateResponse(request, "index.html", _base_context(request))


@app.get("/predict", response_class=HTMLResponse)
def predict_page(request: Request):
    user, redirect = _require_login(request)
    if redirect:
        return redirect
    context = _base_context(request)
    context["error"] = None
    context["can_predict"] = user["role"] == "admin"
    try:
        context["schema"] = load_active_schema()
    except FileNotFoundError as exc:
        context["schema"] = None
        context["error"] = str(exc)
    return templates.TemplateResponse(request, "predict.html", context)


@app.post("/predict", response_class=HTMLResponse)
async def predict(request: Request):
    user, redirect = _require_login(request)
    if redirect:
        return redirect
    context = _base_context(request)
    context["can_predict"] = user["role"] == "admin"

    if user["role"] != "admin":
        context["schema"] = None
        context["error"] = "Your account is read-only (viewer role) and cannot submit predictions."
        return templates.TemplateResponse(request, "predict.html", context, status_code=403)

    try:
        schema = load_active_schema()
    except FileNotFoundError as exc:
        context["schema"] = None
        context["error"] = str(exc)
        return templates.TemplateResponse(request, "predict.html", context, status_code=400)

    context["schema"] = schema
    form = await request.form()
    input_data, problems = _validate_and_build_input(schema, form)

    if problems:
        context["error"] = "Please correct: " + ", ".join(problems)
        return templates.TemplateResponse(request, "predict.html", context, status_code=400)

    try:
        result = predict_transaction(input_data)
    except Exception as exc:
        context["error"] = f"Prediction failed: {exc}"
        return templates.TemplateResponse(request, "predict.html", context, status_code=400)

    _save_prediction_record(schema.name, input_data, result)

    all_training = _load_all_training_summaries()
    context.update(
        {
            "all_training": all_training,
            "active_schema_name": settings.get_active_schema_name(),
            "all_history": {name: _load_version_history(name) for name in all_training},
            "prediction": result,
            "input_data": input_data,
        }
    )
    return templates.TemplateResponse(request, "results.html", context)


@app.get("/results", response_class=HTMLResponse)
def results(request: Request):
    _, redirect = _require_login(request)
    if redirect:
        return redirect
    context = _base_context(request)
    last_prediction = None
    try:
        history = database.get_all_predictions(limit=1)
        last_prediction = history[0] if history else None
    except database.DatabaseUnavailableError as exc:
        logger.warning("Could not load prediction history: %s", exc)

    all_training = _load_all_training_summaries()
    context.update(
        {
            "all_training": all_training,
            "active_schema_name": settings.get_active_schema_name(),
            "all_history": {name: _load_version_history(name) for name in all_training},
            "prediction": last_prediction,
            "input_data": last_prediction["input_data"] if last_prediction else None,
        }
    )
    return templates.TemplateResponse(request, "results.html", context)


@app.get("/dashboard", response_class=HTMLResponse)
def dashboard(request: Request):
    _, redirect = _require_login(request)
    if redirect:
        return redirect
    context = _base_context(request)
    history: list[dict] = []
    pred_stats = {"total_predictions": 0, "fraud_predictions": 0, "legitimate_predictions": 0}
    try:
        history = database.get_all_predictions(limit=200)
        pred_stats = database.get_prediction_stats()
    except database.DatabaseUnavailableError as exc:
        logger.warning("Dashboard prediction history unavailable: %s", exc)

    context.update(
        {
            "all_training": _load_all_training_summaries(),
            "active_schema_name": settings.get_active_schema_name(),
            "history": history,
            "pred_stats": pred_stats,
        }
    )
    return templates.TemplateResponse(request, "dashboard.html", context)


# --------------------------------------------------------------------------
# JSON API -- for a mobile money company's own systems to call directly.
#
# Guarded by a static bearer token (Authorization: Bearer <API_KEY>, set in
# .env) rather than the browser session login above -- a machine-to-machine
# integration can't do a cookie-based login flow. /api/health stays
# unauthenticated since load balancers/uptime monitors need it open.
# --------------------------------------------------------------------------
@app.get("/api/health")
def api_health():
    """Cheap liveness/readiness check for load balancers or monitoring."""
    return {
        "status": "ok",
        "model_trained": _model_is_trained(),
        "active_schema": settings.get_active_schema_name(),
        "db_configured": bool(settings.DATABASE_URL),
    }


@app.get("/api/schema", dependencies=[Depends(auth.require_api_key)])
def api_schema():
    """Field definitions for the currently active model, so an external
    system can build its own integration without hardcoding field names."""
    try:
        schema = load_active_schema()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    return {
        "schema": schema.name,
        "display_name": schema.display_name,
        "sensitive_features": list(schema.sensitive_features),
        "input_fields": list(schema.input_fields),
    }


@app.post("/api/predict", dependencies=[Depends(auth.require_api_key)])
async def api_predict(request: Request):
    """Score a single transaction. Body: a JSON object mapping field names
    (see GET /api/schema) to values. Returns the same shape as a normal
    prediction: prediction, confidence, fraud_probability, top_features."""
    try:
        schema = load_active_schema()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    try:
        payload = await request.json()
    except Exception:
        raise HTTPException(status_code=400, detail="Request body must be valid JSON.")
    if not isinstance(payload, dict):
        raise HTTPException(status_code=400, detail="Request body must be a JSON object of field -> value.")

    input_data, problems = _validate_and_build_input(schema, payload)
    if problems:
        raise HTTPException(status_code=400, detail="Please correct: " + ", ".join(problems))

    try:
        result = predict_transaction(input_data)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Prediction failed: {exc}")

    _save_prediction_record(schema.name, input_data, result)
    return {"schema": schema.name, **result}


@app.post("/api/predict/batch", dependencies=[Depends(auth.require_api_key)])
async def api_predict_batch(file: UploadFile = File(...)):
    """Score many transactions at once from an uploaded CSV. Accepts either
    the same simplified field names as GET /api/schema's input_fields, or
    the original dataset's raw column names (e.g. a fresh batch export in
    PaySim's own format) -- app.utils.engineer_features understands both.
    Capped at settings.MAX_BATCH_ROWS rows per request since scoring happens
    synchronously within the request. No per-row SHAP explanation (see
    predict_batch's docstring) -- use POST /api/predict for that.
    """
    try:
        schema = load_active_schema()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are supported.")

    try:
        df = pd.read_csv(file.file)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Could not read this file as CSV: {exc}")

    if df.empty:
        raise HTTPException(status_code=400, detail="CSV has no rows.")
    if len(df) > settings.MAX_BATCH_ROWS:
        raise HTTPException(
            status_code=400,
            detail=f"Batch too large: {len(df)} rows exceeds the {settings.MAX_BATCH_ROWS}-row limit.",
        )

    expected_columns = {f["name"] for f in schema.input_fields} | set(schema.required_columns)
    if not expected_columns & set(df.columns):
        raise HTTPException(
            status_code=400,
            detail=(
                f"This CSV doesn't look like it matches the active schema ('{schema.display_name}'). "
                f"Expected columns like: {', '.join(sorted(expected_columns)[:6])}"
            ),
        )

    try:
        predictions = predict_batch(df, schema)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Batch prediction failed: {exc}")

    reference_column = next(
        (c for c in ("transaction_id", "reference_id", "TransactionId", "nameOrig") if c in df.columns), None
    )
    amount_column = next((c for c in ("amount", "Amount", "amount_sle") if c in df.columns), None)

    records = []
    for i in range(len(df)):
        pred_row = predictions.iloc[i]
        amount_value = None
        if amount_column is not None and pd.notna(df.iloc[i][amount_column]):
            amount_value = float(df.iloc[i][amount_column])
        records.append(
            {
                "schema_name": schema.name,
                "reference_id": str(df.iloc[i][reference_column]) if reference_column else None,
                "amount": amount_value,
                "input_data": json.loads(df.iloc[i].to_json()),
                "prediction": pred_row["prediction"],
                "confidence": float(pred_row["confidence"]),
                "fraud_probability": float(pred_row["fraud_probability"]),
            }
        )

    try:
        database.save_predictions_bulk(records)
    except database.DatabaseUnavailableError as exc:
        logger.warning("Could not save batch prediction history: %s", exc)

    fraud_count = sum(1 for r in records if r["prediction"] == "Fraud")
    return {
        "schema": schema.name,
        "count": len(records),
        "fraud_count": fraud_count,
        "legitimate_count": len(records) - fraud_count,
        "results": [
            {
                "row": i,
                "reference_id": r["reference_id"],
                "prediction": r["prediction"],
                "confidence": r["confidence"],
                "fraud_probability": r["fraud_probability"],
            }
            for i, r in enumerate(records)
        ],
    }
