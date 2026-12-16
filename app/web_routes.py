"""Staff portal: login, home, Predict Transaction, cases, history, model results and administration."""
from __future__ import annotations

import json
import logging
import math
import uuid
from datetime import datetime, timezone

from fastapi import APIRouter, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates

from app import auth, database, wallet
from app.config import settings
from app.models.predict import load_bundle, predict_transaction
from app.utils import HISTORY_INPUT_COLUMNS, INPUT_FORMATS, PooledSchema, pretty_name

router = APIRouter()
logger = logging.getLogger("fraud_platform")
templates = Jinja2Templates(directory=str(settings.TEMPLATES_DIR))
templates.env.filters["pretty"] = pretty_name
templates.env.filters["pct"] = lambda v: "—" if v is None else f"{float(v) * 100:.1f}%"
templates.env.filters["money"] = lambda v: "—" if v is None else f"{float(v):,.2f}"
templates.env.filters["hm"] = lambda v: str(v)[11:16]
templates.env.filters["when"] = lambda v: str(v)[:16]
templates.env.filters["fromjson"] = lambda v: json.loads(v) if isinstance(v, str) and v else (v or None)
PROTOCOL = "pooled-chronological-4way-v1"
PAGE_INPUT_FORMAT = "harmonised"
STAFF, ACT, ADMIN = ("viewer", "analyst", "admin"), ("analyst", "admin"), ("admin",)
OPEN_CASES = ("New", "Contacting customer")


# ---------------------------------------------------------------- helpers shared with the API
def _model_is_trained() -> bool:
    active_name = settings.get_active_schema_name()
    return active_name is not None and settings.is_trained(active_name)


def _load_all_training_summaries() -> dict[str, dict]:
    summaries: dict[str, dict] = {}
    for schema_name in settings.list_trained_schemas():
        path = settings.training_summary_path(schema_name)
        if path.exists():
            summary = json.loads(path.read_text())
            if summary.get("validation_protocol") == PROTOCOL:
                summaries[schema_name] = summary
    return summaries


def _load_version_history(schema_name: str) -> list[dict]:
    current, history = settings.get_current_version(schema_name), []
    for version in reversed(settings.list_versions(schema_name)):
        path = settings.training_summary_path(schema_name, version=version)
        if path.exists():
            summary = json.loads(path.read_text())
            if summary.get("validation_protocol") == PROTOCOL:
                summary["is_current"] = version == current
                history.append(summary)
    return history


def _validate_and_build_input(schema: PooledSchema, raw: dict, input_format: str = "harmonised") -> tuple[dict, list[str]]:
    """Check fields against the input format and coerce them; returns (input_data, problems)."""
    input_data: dict = {}
    problems: list[str] = []
    for field in INPUT_FORMATS[input_format]["fields"] if input_format in INPUT_FORMATS else schema.input_fields:
        raw_value = raw.get(field["name"], "")
        raw_value = "" if raw_value is None else str(raw_value).strip()
        if field.get("required") and not raw_value:
            problems.append(field["label"])
        elif field["type"] == "number" and raw_value:
            try:
                number = float(raw_value)
            except ValueError:
                problems.append(f"{field['label']} must be a number")
                continue
            if not math.isfinite(number):
                problems.append(f"{field['label']} must be finite")
            elif field.get("min") is not None and number < field["min"]:
                problems.append(f"{field['label']} must be at least {field['min']}")
            elif field.get("max") is not None and number > field["max"]:
                problems.append(f"{field['label']} must be at most {field['max']}")
            else:
                input_data[field["name"]] = number
        elif field["type"] == "select" and raw_value and raw_value not in field.get("options", []):
            problems.append(f"{field['label']} must be one of the listed options")
        elif field["type"] == "text" and len(raw_value) > field.get("max_length", 500):
            problems.append(f"{field['label']} is too long")
        else:
            input_data[field["name"]] = raw_value or field.get("default", "")
    return input_data, problems


def _history_note(supplied: set, metadata: dict) -> str | None:
    missing = [c for c in HISTORY_INPUT_COLUMNS if c not in supplied] if metadata.get("history_inputs_used") else []
    return ("This model uses account history. Not supplied, so treated as 'no earlier transaction on record': "
            + ", ".join(missing) + ".") if missing else None


def _save_prediction_record(schema_name: str, input_data: dict, result: dict) -> bool:
    """Persist a scored prediction; returns False (and the caller says so) if it was not saved."""
    try:
        database.save_prediction({
            "schema_name": schema_name, "reference_id": input_data.get("reference_id") or None,
            "amount": float(input_data.get("amount") or 0), "input_data": input_data,
            **{k: result.get(k) for k in ("prediction", "confidence", "fraud_probability", "model_version",
                                          "model_variant", "decision_threshold")}})
        return True
    except database.DatabaseUnavailableError as exc:
        logger.warning("Could not save prediction history: %s", exc)
        return False


def _error_code() -> str:
    return "E-" + uuid.uuid4().hex[:4].upper()


def _base_context(request: Request) -> dict:
    user = auth.get_current_user(request)
    try:
        _, metadata, version = load_bundle()
        model = {"version": version, "threshold": metadata.get("threshold"), "name": metadata.get("model_name")}
    except FileNotFoundError:
        model = None
    try:
        counts = database.case_counts() if user else {}
    except database.DatabaseUnavailableError:
        counts = {}
    return {"request": request, "app_name": settings.APP_NAME, "user": user, "model": model,
            "model_trained": _model_is_trained(), "open_cases": sum(counts.get(s, 0) for s in OPEN_CASES),
            "case_counts": counts, "active_schema_name": settings.get_active_schema_name()}


def _render(request: Request, template: str, status_code: int = 200, **extra):
    return templates.TemplateResponse(request, template, {**_base_context(request), **extra}, status_code=status_code)


def _require_login(request: Request, roles=STAFF):
    """(user, None) when allowed; otherwise (None, a redirect to login or a 403 page)."""
    user = auth.get_current_user(request)
    if user is None:
        return None, RedirectResponse(url=f"/login?next={request.url.path}", status_code=303)
    if user["role"] not in roles:
        return None, _render(request, "message.html", 403, title="Not allowed",
                             message="Your role cannot open this page. Ask an administrator if you need access.")
    return user, None


# ---------------------------------------------------------------- login
@router.get("/login", response_class=HTMLResponse)
def login_page(request: Request):
    if auth.get_current_user(request) or request.session.get("customer_id"):
        return RedirectResponse(url="/" if auth.get_current_user(request) else "/app", status_code=303)
    return _render(request, "login.html", error=None)


@router.post("/login", response_class=HTMLResponse)
async def login_submit(request: Request):
    """One form for everyone: a staff username and password, or a customer's phone number and PIN."""
    form = await request.form()
    name, secret = str(form.get("username", "")).strip(), str(form.get("password", ""))
    try:
        user = auth.verify_login(name, secret)
        customer = None if user else wallet.login(name, secret)
        error = None if user or customer else "Those login details are not correct."
    except database.DatabaseUnavailableError:
        user, customer, error = None, None, "Login is not available right now. Please try again shortly."
    if error:
        return _render(request, "login.html", 400, error=error, username=name)
    request.session.clear()  # never leave a staff and a customer session open together
    if customer:
        request.session["customer_id"] = customer["id"]
        return RedirectResponse(url="/app", status_code=303)
    auth.login_user(request, user)
    next_url = request.query_params.get("next") or "/"
    return RedirectResponse(url=next_url if next_url.startswith("/") and not next_url.startswith("//") else "/",
                            status_code=303)


@router.post("/logout")
def logout(request: Request):
    auth.logout_user(request)
    return RedirectResponse(url="/login", status_code=303)


# ---------------------------------------------------------------- analyst pages
def _line(values: list, width: int = 280, height: int = 110) -> str:
    """SVG polyline points for values on a 0-1 scale."""
    step = width / max(1, len(values) - 1)
    return " ".join(f"{30 + i * step:.1f},{10 + height - (v or 0) * height:.1f}" for i, v in enumerate(values))


def _research() -> dict:
    """Staff research dashboard: model, calibration, fairness and workload figures from saved reports and the wallet."""
    summary = _load_all_training_summaries().get("pooled") or {}
    versions = list(reversed(_load_version_history("pooled")))
    metrics, post = summary.get("metrics", {}), summary.get("evaluation", {}).get("post_transaction", {})
    bins = post.get("calibration", {}).get("reliability_bins", [])
    fair = summary.get("fairness_report", {}).get("by_attribute", {})
    stats = database.platform_stats()
    threshold = metrics.get("threshold") or 0.5
    risks = stats["risks"]
    counts = [sum(r < threshold for r in risks), sum(threshold <= r < 0.5 for r in risks), sum(r >= 0.5 for r in risks)]
    total, offset, donut = max(1, sum(counts)), 0.0, []
    for name, colour, n in zip(("Low", "Medium", "High"), ("#1d9e75", "#e8b432", "#d64545"), counts):
        donut.append({"name": name, "colour": colour, "pct": 100 * n / total, "dash": 251.3 * n / total, "offset": -offset})
        offset += 251.3 * n / total
    busiest = max(stats["hours"].values(), default=0) or 1
    return {
        "summary": summary, "versions": [f"v{v['version']}" for v in versions],
        "recall_line": _line([v["metrics"].get("recall") for v in versions]),
        "f1_line": _line([v["metrics"].get("f1_score") for v in versions]),
        "calibration": [{"x": 30 + b["mean_predicted"] * 160, "y": 170 - b["observed_fraud_rate"] * 160} for b in bins],
        "donut": donut, "risk_count": sum(counts),
        "workload": [{"hour": h, "n": stats["hours"].get(h, 0), "h": 90 * stats["hours"].get(h, 0) / busiest} for h in range(24)],
        "gender_gap": fair.get("simC_sex", {}).get("false_positive_rate_difference"),
        "location_gap": fair.get("simC_residence", {}).get("false_positive_rate_difference"),
        "max_sim_gap": max((r["false_positive_rate_difference"] or 0 for k, r in fair.items() if k.startswith("sim")), default=None),
        "small_groups": [f"{pretty_name(k)}: {', '.join(r['small_groups'])}" for k, r in fair.items() if r.get("small_groups")],
        "stability": summary.get("explanation_evaluation", {}).get("stability", {}).get("mean_spearman_rank_correlation"),
        "ece": post.get("calibration", {}).get("expected_calibration_error"), "recall": metrics.get("recall"),
    }


def _investigation(request: Request, user: dict, txn_id=None, status_code: int = 200, **extra):
    """Analyst view: live transactions on the left, the selected transaction's risk, drivers and case on the right."""
    live = database.recent_transactions(14)
    if txn_id is None:
        open_cases = [c for c in database.list_cases(limit=50) if c["status"] in OPEN_CASES]
        txn_id = open_cases[0]["transaction_id"] if open_cases else (live[0]["id"] if live else None)
    txn = database.get_transaction(int(txn_id)) if txn_id else None
    link = database.case_for_transaction(txn["id"]) if txn else None
    return _render(request, "investigate.html", status_code, live=live, txn=txn,
                   case=database.get_case(link["id"]) if link else None,
                   explanation=json.loads(txn["explanation"] or "null") if txn else None,
                   statuses=database.CASE_STATUSES[1:], can_act=user["role"] in ACT,
                   **{"whatif": None, "notice": None, **extra})


@router.get("/", response_class=HTMLResponse)
def home(request: Request, txn: int | None = None):
    user, denied = _require_login(request)
    if denied:
        return denied
    try:
        if user["role"] == "admin":
            return RedirectResponse(url="/admin", status_code=303)
        if user["role"] == "viewer":
            return _render(request, "research.html", **_research())
        return _investigation(request, user, txn)
    except database.DatabaseUnavailableError:
        return _render(request, "message.html", 503, title="Database unavailable", message="Try again shortly.")


@router.get("/research", response_class=HTMLResponse)
def research(request: Request):
    _, denied = _require_login(request)
    return denied or _render(request, "research.html", **_research())


def _predict_form(request: Request, status_code: int = 200, **extra):
    return _render(request, "predict.html", status_code, **{"error": None, "values": {}, "kinds": wallet.KINDS, **extra})


@router.get("/predict", response_class=HTMLResponse)
def predict_page(request: Request):
    _, denied = _require_login(request, ACT)
    return denied or _predict_form(request)


@router.post("/predict", response_class=HTMLResponse)
async def predict(request: Request):
    _, denied = _require_login(request, ACT)
    if denied:
        return denied
    values = dict(await request.form())
    try:
        input_data, result = wallet.check(values.get("phone", ""), values.get("kind", ""), values.get("amount"),
                                          values.get("counterparty", ""))
    except database.DatabaseUnavailableError:
        return _predict_form(request, 503, values=values, error="Customer records are not available right now. Try again shortly.")
    except wallet.InputError as exc:
        return _predict_form(request, 400, values=values, error=str(exc))
    except Exception:
        code = _error_code()
        logger.exception("Prediction failed (%s)", code)
        return _predict_form(request, 500, values=values, error=f"We could not score this transaction. Try again; "
                             f"if it keeps happening, quote {code} to the administrator.")
    input_data["reference_id"] = f"CHK-{uuid.uuid4().hex[:10].upper()}"
    result["saved"] = _save_prediction_record("pooled", {**input_data, "input_format": PAGE_INPUT_FORMAT}, result)
    return _render(request, "prediction_result.html", prediction=result, input_data=input_data,
                   input_fields=INPUT_FORMATS[PAGE_INPUT_FORMAT]["fields"])


@router.get("/cases", response_class=HTMLResponse)
def cases_page(request: Request, status: str = "New"):
    _, denied = _require_login(request)
    if denied:
        return denied
    status = status if status in database.CASE_STATUSES else None
    return _render(request, "cases.html", cases=database.list_cases(status), status=status,
                   statuses=database.CASE_STATUSES)


def _whatif(txn: dict, amount: float, hour: float) -> dict:
    """Re-score a stored transaction with a different amount and hour; never saved."""
    data = json.loads(txn["input_data"])
    sign = 1 if txn["kind"] == "CASH_IN" else -1
    data.update(amount=amount, hour_of_day=hour, sender_balance_after=data["sender_balance_before"] + sign * amount)
    if data["counterparty_type"] == "Customer":
        data["recipient_balance_after"] = data["recipient_balance_before"] + amount
    return predict_transaction(data, variant=txn.get("model_variant") or "baseline")


@router.api_route("/cases/{case_id}", methods=["GET", "POST"], response_class=HTMLResponse)
async def case_page(request: Request, case_id: int):
    user, denied = _require_login(request)
    if denied:
        return denied
    case = database.get_case(case_id)
    if case is None:
        return _render(request, "message.html", 404, title="Case not found", message="There is no case with that number.")
    form, txn_id = (dict(await request.form()) if request.method == "POST" else {}), case["transaction_id"]
    if form and user["role"] not in ACT:
        return _investigation(request, user, txn_id, 403, notice="Your account is read-only.")
    if form.get("action") == "What-if":
        try:
            return _investigation(request, user, txn_id, whatif=_whatif(case["transaction"], float(form["amount"]),
                                                                         float(form["hour"])))
        except (KeyError, ValueError):
            return _investigation(request, user, txn_id, notice="Enter a valid amount and an hour from 0 to 23.")
    if form.get("action") == "Manual hold requested" and not form.get("note", "").strip():
        return _investigation(request, user, txn_id, notice="A manual hold needs a reason in the note.")
    if form.get("action"):
        database.case_action(case_id, user["username"], form["action"], form.get("note", "").strip())
        return RedirectResponse(url=f"/?txn={txn_id}", status_code=303)
    return _investigation(request, user, txn_id)


@router.get("/dashboard", response_class=HTMLResponse)
def dashboard(request: Request):
    _, denied = _require_login(request)
    if denied:
        return denied
    try:
        transactions, predictions = database.recent_transactions(200), database.get_all_predictions(200)
    except database.DatabaseUnavailableError as exc:
        logger.warning("History unavailable: %s", exc)
        transactions, predictions = [], []
    return _render(request, "dashboard.html", transactions=transactions, history=predictions)


@router.get("/results", response_class=HTMLResponse)
def results(request: Request):
    _, denied = _require_login(request)
    return denied or _render(request, "results.html", all_training=_load_all_training_summaries())


@router.get("/results/{schema_name}", response_class=HTMLResponse)
def model_result(request: Request, schema_name: str):
    _, denied = _require_login(request)
    if denied:
        return denied
    training = _load_all_training_summaries().get(schema_name)
    if training is None:
        return _render(request, "results.html", 404, all_training=_load_all_training_summaries(),
                       error="There is no trained model report for this dataset yet.")
    return _render(request, "model_result.html", training=training, all_history=_load_version_history(schema_name))


# ---------------------------------------------------------------- administration
@router.api_route("/admin", methods=["GET", "POST"], response_class=HTMLResponse)
async def admin_page(request: Request, tab: str = "dashboard"):
    user, denied = _require_login(request, ADMIN)
    if denied:
        return denied
    form, notice = (dict(await request.form()) if request.method == "POST" else {}), None
    try:
        if form.get("action") == "create_user":
            if form.get("role") not in auth.ROLES or len(form.get("password", "")) < 8:
                raise ValueError("Choose a role and a password of at least 8 characters.")
            database.create_user(form["username"].strip(), auth.hash_password(form["password"]), form["role"])
            database.audit(user["username"], "Create or reset user", f"{form['username']} as {form['role']}")
        elif form.get("action") == "delete_user" and form.get("username") != user["username"]:
            database.delete_user(form["username"])
            database.audit(user["username"], "Delete user", form["username"])
        elif form.get("action") == "restore":
            if form.get("confirm") != form.get("version"):
                raise ValueError("Type the version number to confirm the restore.")
            settings.set_current_version("pooled", int(form["version"]))
            database.audit(user["username"], "Restore model version", f"v{form['version']}: {form.get('reason', '')}")
        if form:
            return RedirectResponse(url=f"/admin?tab={tab}", status_code=303)
    except ValueError as exc:
        notice = str(exc)
    versions = _load_version_history("pooled")
    limits = {"Rate limit per minute": settings.API_RATE_LIMIT_PER_MINUTE, "Batch rows": settings.MAX_BATCH_ROWS,
              "JSON body bytes": settings.MAX_JSON_BYTES, "Wallet model source": settings.WALLET_MODEL_SOURCE,
              "Database": "SQLite (local)" if database._sqlite() else "PostgreSQL (Supabase)"}
    return _render(request, "admin.html", tab=tab, notice=notice, roles=auth.ROLES, users=database.list_users(),
                   versions=versions, live=next((v for v in versions if v["is_current"]), None), limits=limits,
                   audit_log=database.audit_log(), stats=database.platform_stats(), api_key_set=bool(settings.API_KEY))
