"""
FastAPI application entrypoint.

Serves prediction, results, and dashboard pages (behind a browser login --
see app/auth.py), plus a small JSON API (/api/*, behind a bearer API key)
for programmatic integration. Model training is not a web action -- prepare
the source CSVs with `python scripts/prepare_datasets.py`, then run
`python train.py` from the project root to train (or retrain) from the
chronological partitions. See app/models/train.py and the root train.py CLI.
Manage login accounts with `python manage_users.py`.
"""
from __future__ import annotations

import json
import logging
import math
from io import BytesIO

import pandas as pd
from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from starlette.middleware.sessions import SessionMiddleware

from app import auth, database
from app.config import settings
from app.models.predict import available_variants, load_active_schema, load_bundle, predict_batch, predict_transaction
from app.utils import INPUT_FORMATS, PooledSchema, detect_raw_source, harmonize_raw, pretty_name

PROTOCOL = "pooled-chronological-4way-v1"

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
            summary = json.loads(path.read_text())
            # Legacy per-source runs predate the pooled protocol and are not shown.
            if summary.get("validation_protocol") == PROTOCOL:
                summaries[schema_name] = summary
    # Largest available dataset first for stable overview ordering.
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
        if summary.get("validation_protocol") != PROTOCOL:
            continue
        summary["is_current"] = version == current
        history.append(summary)
    return history


def _input_format(value) -> str:
    value = str(value or "").strip().lower()
    return value if value in INPUT_FORMATS else "paysim"


def _validate_and_build_input(schema: PooledSchema, raw: dict, input_format: str = "harmonised") -> tuple[dict, list[str]]:
    """Check submitted fields against schema.input_fields and coerce them
    into the dict predict_transaction() expects. `raw` can be form data
    (HTML /predict) or a parsed JSON body (POST /api/predict) -- both
    support .get(name, default), which is all this needs. Returns
    (input_data, problems); problems is empty on success."""
    input_data: dict = {}
    problems: list[str] = []
    fields = INPUT_FORMATS[input_format]["fields"] if input_format in INPUT_FORMATS else schema.input_fields
    for field in fields:
        raw_value = raw.get(field["name"], "")
        raw_value = "" if raw_value is None else str(raw_value).strip()
        if field.get("required") and not raw_value:
            problems.append(field["label"])
            continue
        if field["type"] == "number" and raw_value:
            try:
                number = float(raw_value)
            except ValueError:
                problems.append(f"{field['label']} must be a number")
                continue
            if not math.isfinite(number):
                problems.append(f"{field['label']} must be finite")
                continue
            if field.get("min") is not None and number < field["min"]:
                problems.append(f"{field['label']} must be at least {field['min']}")
                continue
            if field.get("max") is not None and number > field["max"]:
                problems.append(f"{field['label']} must be at most {field['max']}")
                continue
            input_data[field["name"]] = number
            continue
        if field["type"] == "select" and raw_value and raw_value not in field.get("options", []):
            problems.append(f"{field['label']} must be one of the listed options")
            continue
        if field["type"] == "text" and len(raw_value) > field.get("max_length", 500):
            problems.append(f"{field['label']} is too long")
            continue
        input_data[field["name"]] = raw_value or field.get("default", "")
    return input_data, problems


def _save_prediction_record(schema_name: str, input_data: dict, result: dict) -> bool:
    """Persist a scored prediction; returns False (and the caller says so) if it was not saved."""
    reference_id = input_data.get("transaction_id") or input_data.get("reference_id") or None
    try:
        amount = float(input_data.get("amount", input_data.get("amount_sle", 0)) or 0)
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
                "model_version": result.get("model_version"),
                "model_variant": result.get("model_variant"),
                "decision_threshold": result.get("decision_threshold"),
            }
        )
        return True
    except database.DatabaseUnavailableError as exc:
        logger.warning("Could not save prediction history: %s", exc)
        return False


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
    summaries = _load_all_training_summaries()
    return {
        "request": request,
        "app_name": settings.APP_NAME,
        "model_trained": _model_is_trained(),
        "db_configured": bool(settings.DATABASE_URL),
        "user": auth.get_current_user(request),
        "active_schema_name": settings.get_active_schema_name(),
        "nav_models": [
            {
                "name": name,
                "display_name": summary["schema_display_name"],
                "version": summary["version"],
            }
            for name, summary in summaries.items()
        ],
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
    if not next_url.startswith("/") or next_url.startswith("//"):
        next_url = "/"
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
    context["input_formats"] = INPUT_FORMATS
    context["input_format"] = _input_format(request.query_params.get("format"))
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
    input_format = _input_format(form.get("input_format"))
    context["input_formats"] = INPUT_FORMATS
    context["input_format"] = input_format
    input_data, problems = _validate_and_build_input(schema, form, input_format)

    if problems:
        context["error"] = "Please correct: " + ", ".join(problems)
        return templates.TemplateResponse(request, "predict.html", context, status_code=400)

    try:
        result = predict_transaction(input_data, input_format=input_format)
    except Exception as exc:
        context["error"] = f"Prediction failed: {exc}"
        return templates.TemplateResponse(request, "predict.html", context, status_code=400)

    result["saved"] = _save_prediction_record(schema.name, {**input_data, "input_format": input_format}, result)

    context.update(
        {
            "prediction": result,
            "input_data": input_data,
            "input_fields": INPUT_FORMATS[input_format]["fields"],
            "format_label": INPUT_FORMATS[input_format]["label"],
            "schema": schema,
        }
    )
    return templates.TemplateResponse(request, "prediction_result.html", context)


@app.get("/results", response_class=HTMLResponse)
def results(request: Request):
    _, redirect = _require_login(request)
    if redirect:
        return redirect
    context = _base_context(request)
    context["all_training"] = _load_all_training_summaries()
    return templates.TemplateResponse(request, "results.html", context)


@app.get("/results/{schema_name}", response_class=HTMLResponse)
def model_result(request: Request, schema_name: str):
    _, redirect = _require_login(request)
    if redirect:
        return redirect
    context = _base_context(request)
    summaries = _load_all_training_summaries()
    training = summaries.get(schema_name)
    if training is None:
        context.update(
            {
                "all_training": summaries,
                "error": "There is no trained model report for this dataset yet.",
            }
        )
        return templates.TemplateResponse(request, "results.html", context, status_code=404)
    context.update(
        {
            "training": training,
            "all_history": _load_version_history(schema_name),
        }
    )
    return templates.TemplateResponse(request, "model_result.html", context)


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
        _, metadata, version = load_bundle()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
    return {
        "schema": schema.name,
        "display_name": schema.display_name,
        "model_version": version,
        "model_name": metadata.get("model_name"),
        "decision_threshold": metadata.get("threshold"),
        "default_variant": metadata.get("default_variant", "baseline"),
        "variants": metadata.get("variants", {}),
        "decision_policy": metadata.get("decision_policy"),
        "audit_group_features": list(schema.audit_group_features),
        "demographic_features_observed": [],
        "demographic_inputs_accepted": [],
        "input_fields": list(schema.input_fields),
        "input_formats": {k: {"label": v["label"], "fields": list(v["fields"])} for k, v in INPUT_FORMATS.items()},
        "optional_parameters": {"input_format": "harmonised (default), paysim or momtsim",
                                "model_variant": "baseline (default) or reweighted", "explain": "true (default) or false"},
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

    input_format = str(payload.get("input_format") or request.query_params.get("input_format") or "harmonised").lower()
    if input_format not in INPUT_FORMATS:
        raise HTTPException(status_code=400, detail=f"input_format must be one of: {', '.join(INPUT_FORMATS)}")
    input_data, problems = _validate_and_build_input(schema, payload, input_format)
    if problems:
        raise HTTPException(status_code=400, detail="Please correct: " + ", ".join(problems))
    variant = str(payload.get("model_variant") or request.query_params.get("model_variant") or "baseline")
    if variant not in available_variants():
        raise HTTPException(status_code=400, detail=f"model_variant must be one of: {', '.join(available_variants())}")
    explain = str(payload.get("explain", request.query_params.get("explain", "true"))).lower() != "false"

    try:
        result = predict_transaction(input_data, variant=variant, explain=explain, input_format=input_format)
    except Exception:
        logger.exception("Prediction failed")
        raise HTTPException(status_code=500, detail="Prediction failed; the error has been logged.")

    saved = _save_prediction_record(schema.name, {**input_data, "input_format": input_format}, result)
    return {
        "schema": schema.name, **result, "saved": saved,
        "persistence_note": None if saved else "Scored but NOT saved to the audit history (database unavailable).",
    }


@app.post("/api/predict/batch", dependencies=[Depends(auth.require_api_key)])
async def api_predict_batch(request: Request, file: UploadFile = File(...)):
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

    if not (file.filename or "").lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are supported.")

    try:
        content = await file.read(settings.MAX_BATCH_BYTES + 1)
        if len(content) > settings.MAX_BATCH_BYTES:
            raise HTTPException(
                status_code=413,
                detail=f"CSV upload exceeds the {settings.MAX_BATCH_BYTES}-byte limit.",
            )
        df = pd.read_csv(BytesIO(content))
    except Exception as exc:
        if isinstance(exc, HTTPException):
            raise
        raise HTTPException(status_code=400, detail=f"Could not read this file as CSV: {exc}")

    if df.empty:
        raise HTTPException(status_code=400, detail="CSV has no rows.")
    if len(df) > settings.MAX_BATCH_ROWS:
        raise HTTPException(
            status_code=400,
            detail=f"Batch too large: {len(df)} rows exceeds the {settings.MAX_BATCH_ROWS}-row limit.",
        )

    variant = request.query_params.get("model_variant", "baseline")
    if variant not in available_variants():
        raise HTTPException(status_code=400, detail=f"model_variant must be one of: {', '.join(available_variants())}")
    raw_source = detect_raw_source(df.columns)
    if raw_source is not None:
        # Raw PaySim / MoMTSim export: map to the harmonised schema first.
        harmonised = harmonize_raw(df, raw_source)
        harmonised["hour_of_day"] = pd.to_numeric(harmonised["step"], errors="coerce") % 24
        # Raw account identifiers are not needed for scoring and are not retained.
        df = harmonised.drop(columns=["sender_id", "recipient_id"], errors="ignore")
    elif not set(schema.required_columns).issubset(df.columns):
        raise HTTPException(
            status_code=400,
            detail=(
                "CSV must use the harmonised columns (" + ", ".join(schema.required_columns) + ") "
                "or a complete raw PaySim / MoMTSim column set."
            ),
        )

    try:
        predictions = predict_batch(df, variant=variant)
    except Exception:
        logger.exception("Batch prediction failed")
        raise HTTPException(status_code=500, detail="Batch prediction failed; the error has been logged.")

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
                "decision_threshold": float(pred_row["decision_threshold"]),
                "model_version": int(pred_row["model_version"]),
                "model_variant": pred_row["model_variant"],
            }
        )

    saved = True
    try:
        database.save_predictions_bulk(records)
    except database.DatabaseUnavailableError as exc:
        logger.warning("Could not save batch prediction history: %s", exc)
        saved = False

    flagged = sum(1 for r in records if r["prediction"] == "FRAUD")
    return {
        "schema": schema.name,
        "model_variant": variant,
        "saved": saved,
        "count": len(records),
        "fraud_count": flagged,
        "legitimate_count": len(records) - flagged,
        "results": [
            {
                "row": i,
                "reference_id": r["reference_id"],
                "prediction": r["prediction"],
                "confidence": r["confidence"],
                "fraud_probability": r["fraud_probability"],
                "decision_threshold": r["decision_threshold"],
                "model_version": r["model_version"],
            }
            for i, r in enumerate(records)
        ],
    }
