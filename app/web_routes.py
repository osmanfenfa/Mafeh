"""Browser session, login and HTML page routes."""
from __future__ import annotations

import json
import logging
import math

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from app import auth, database
from app.config import settings
from app.models.predict import load_active_schema, predict_transaction
from app.utils import HISTORY_INPUT_COLUMNS, INPUT_FORMATS, PooledSchema, pretty_name

router = APIRouter()
logger = logging.getLogger("fraud_platform")
templates = Jinja2Templates(directory=str(settings.TEMPLATES_DIR))
templates.env.filters["pretty"] = pretty_name
PROTOCOL = "pooled-chronological-4way-v1"
PAGE_INPUT_FORMAT = "harmonised"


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


def _history_note(supplied: set, metadata: dict) -> str | None:
    """Say so when the served model uses account history but some history fields were not supplied."""
    if not metadata.get("history_inputs_used"):
        return None
    missing = [c for c in HISTORY_INPUT_COLUMNS if c not in supplied]
    if not missing:
        return None
    return ("This model uses account history. Not supplied, so treated as 'no earlier transaction on record': "
            + ", ".join(missing) + ". Supply them from your transaction history store for an accurate score.")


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


@router.get("/login", response_class=HTMLResponse)
def login_page(request: Request):
    if auth.get_current_user(request) is not None:
        return RedirectResponse(url="/", status_code=303)
    return templates.TemplateResponse(
        request, "login.html", {"request": request, "app_name": settings.APP_NAME, "error": None}
    )


@router.post("/login", response_class=HTMLResponse)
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


@router.post("/logout")
def logout(request: Request):
    auth.logout_user(request)
    return RedirectResponse(url="/login", status_code=303)


@router.get("/", response_class=HTMLResponse)
def home(request: Request):
    _, redirect = _require_login(request)
    if redirect:
        return redirect
    return templates.TemplateResponse(request, "index.html", _base_context(request))


@router.get("/predict", response_class=HTMLResponse)
def predict_page(request: Request):
    user, redirect = _require_login(request)
    if redirect:
        return redirect
    context = _base_context(request)
    context["error"] = None
    context["can_predict"] = user["role"] == "admin"
    context["input_formats"] = INPUT_FORMATS
    context["input_format"] = PAGE_INPUT_FORMAT
    try:
        context["schema"] = load_active_schema()
    except FileNotFoundError as exc:
        context["schema"] = None
        context["error"] = str(exc)
    return templates.TemplateResponse(request, "predict.html", context)


@router.post("/predict", response_class=HTMLResponse)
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
    input_format = PAGE_INPUT_FORMAT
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


@router.get("/results", response_class=HTMLResponse)
def results(request: Request):
    _, redirect = _require_login(request)
    if redirect:
        return redirect
    context = _base_context(request)
    context["all_training"] = _load_all_training_summaries()
    return templates.TemplateResponse(request, "results.html", context)


@router.get("/results/{schema_name}", response_class=HTMLResponse)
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


@router.get("/dashboard", response_class=HTMLResponse)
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
