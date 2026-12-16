"""Machine-to-machine JSON and CSV prediction endpoints."""
from __future__ import annotations

import json
import logging
from io import BytesIO

import pandas as pd
from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile

from app import auth, database
from app.config import settings
from app.models.predict import available_variants, load_active_schema, load_bundle, predict_batch, predict_transaction
from app.utils import INPUT_FORMATS, detect_raw_source, harmonize_raw
from app.web_routes import (
    _history_note, _model_is_trained, _save_prediction_record, _validate_and_build_input,
)

router = APIRouter()
logger = logging.getLogger("fraud_platform")
API_GUARDS = [Depends(auth.require_api_key), Depends(auth.rate_limit)]
BATCH_GUARDS = [Depends(auth.require_api_key), Depends(auth.rate_limit_batch)]


async def _read_json_body(request: Request):
    body = bytearray()
    async for chunk in request.stream():
        body.extend(chunk)
        if len(body) > settings.MAX_JSON_BYTES:
            raise HTTPException(status_code=413, detail=f"Request body exceeds the {settings.MAX_JSON_BYTES}-byte limit.")
    try:
        return json.loads(bytes(body))
    except ValueError:
        raise HTTPException(status_code=400, detail="Request body must be valid JSON.")


@router.get("/api/health")
def api_health():
    """Cheap liveness/readiness check for load balancers or monitoring."""
    return {
        "status": "ok",
        "model_trained": _model_is_trained(),
        "active_schema": settings.get_active_schema_name(),
        "db_configured": bool(settings.DATABASE_URL),
    }


@router.get("/api/schema", dependencies=API_GUARDS)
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


@router.post("/api/predict", dependencies=API_GUARDS)
async def api_predict(request: Request):
    """Score a single transaction. Body: a JSON object mapping field names
    (see GET /api/schema) to values. Returns the same shape as a normal
    prediction: prediction, confidence, fraud_probability, top_features."""
    try:
        schema = load_active_schema()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))

    payload = await _read_json_body(request)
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
    _, metadata, _ = load_bundle()
    return {
        "schema": schema.name, **result, "saved": saved,
        "history_note": _history_note({k for k, v in payload.items() if v not in ("", None)}, metadata),
        "persistence_note": None if saved else "Scored but NOT saved to the audit history (database unavailable).",
    }


@router.post("/api/predict/batch", dependencies=BATCH_GUARDS)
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
    _, metadata, _ = load_bundle()
    return {
        "schema": schema.name,
        "model_variant": variant,
        "saved": saved,
        "history_note": _history_note(set(df.columns), metadata),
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


# ---------------------------------------------------------------- wallet and cases (operator integration)
def _db_call(fn, *args):
    try:
        return fn(*args)
    except database.DatabaseUnavailableError:
        raise HTTPException(status_code=503, detail="Database unavailable.")


@router.post("/api/transactions", dependencies=API_GUARDS)
async def api_transaction(request: Request):
    """Post a wallet transaction for a registered customer; it is scored and a case is opened when flagged.
    Body: {"sender_phone", "kind": TRANSFER|CASH_IN|CASH_OUT|PAYMENT, "amount", "counterparty"}."""
    from app import wallet
    body = await _read_json_body(request)
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="Request body must be a JSON object.")
    customer = _db_call(database.get_customer, None, wallet.normalise_phone(body.get("sender_phone", "")))
    if customer is None:
        raise HTTPException(status_code=404, detail="No customer with that phone number.")
    try:
        txn = _db_call(wallet.transact, customer["id"], body.get("kind"), body.get("amount"), body.get("counterparty", ""))
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    keys = ("id", "reference_id", "kind", "amount", "status", "label", "risk", "model_version", "model_variant",
            "decision_threshold")
    return {**{k: txn[k] for k in keys}, "saved": True}


@router.get("/api/cases", dependencies=API_GUARDS)
def api_cases(status: str | None = None):
    if status and status not in database.CASE_STATUSES:
        raise HTTPException(status_code=400, detail=f"status must be one of: {', '.join(database.CASE_STATUSES)}")
    return {"cases": _db_call(database.list_cases, status)}


@router.get("/api/cases/{case_id}", dependencies=API_GUARDS)
def api_case(case_id: int):
    case = _db_call(database.get_case, case_id)
    if case is None:
        raise HTTPException(status_code=404, detail="Case not found.")
    case["transaction"]["explanation"] = json.loads(case["transaction"]["explanation"] or "null")
    case["transaction"]["input_data"] = json.loads(case["transaction"]["input_data"] or "null")
    return case


@router.post("/api/cases/{case_id}/actions", dependencies=API_GUARDS)
async def api_case_action(request: Request, case_id: int):
    """Body: {"action": one of the case statuses or a free action, "note", "username"}."""
    body = await _read_json_body(request)
    action = str((body or {}).get("action", "")).strip()
    if not action:
        raise HTTPException(status_code=400, detail="action is required.")
    try:
        _db_call(database.case_action, case_id, str(body.get("username") or "api"), action, str(body.get("note", "")))
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc))
    return {"case_id": case_id, "recorded": action}
