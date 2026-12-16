"""Customer wallet: register, post a transaction, score it with the live model and open a case when flagged."""
from __future__ import annotations

import json
import logging
import math
import time
import uuid
from datetime import datetime, timezone

from app import auth, database
from app.config import settings
from app.models.predict import predict_transaction

KINDS = {"TRANSFER": "Send money", "CASH_IN": "Cash in", "CASH_OUT": "Cash out", "PAYMENT": "Pay merchant"}
logger = logging.getLogger("fraud_platform")


class InputError(ValueError):
    """Something the person typed needs correcting; the message is safe to show."""


def normalise_phone(raw: str) -> str:
    """Sierra Leone numbers: keep the 8-digit national number (076 123 456 or +232 76 123 456)."""
    digits = "".join(c for c in str(raw) if c.isdigit())
    return digits[-8:] if len(digits) >= 8 else ""


def register(phone: str, name: str, pin: str) -> int:
    phone, name = normalise_phone(phone), name.strip()
    if not phone:
        raise InputError("Enter a valid Sierra Leone phone number.")
    if not name:
        raise InputError("Enter your name.")
    if not (pin.isdigit() and len(pin) == 4):
        raise InputError("Your PIN must be 4 digits.")
    if database.get_customer(phone=phone):
        raise InputError("This phone number is already registered. Log in instead.")
    return database.create_customer(phone, name, auth.hash_password(pin))


def login(phone: str, pin: str) -> "dict | None":
    customer = database.get_customer(phone=normalise_phone(phone))
    return customer if customer and auth.verify_password(pin, customer["pin_hash"]) else None


def prepare(customer: dict, kind: str, amount, counterparty: str) -> tuple:
    """Validate a transaction and read everything else the model needs from the customer's own records."""
    if kind not in KINDS:
        raise InputError("Choose a valid transaction type.")
    try:
        amount = round(float(amount), 2)
    except (TypeError, ValueError):
        amount = float("nan")
    if not math.isfinite(amount) or amount <= 0:
        raise InputError("Enter an amount greater than 0.")
    recipient = None
    if kind == "TRANSFER":
        recipient = database.get_customer(phone=normalise_phone(counterparty))
        if recipient is None or recipient["id"] == customer["id"]:
            raise InputError("No other MAFeh wallet uses that phone number.")
        counterparty = recipient["phone"]
    else:
        counterparty = str(counterparty).strip().upper()[:40]
        if not counterparty:
            raise InputError("Enter the agent or merchant code.")

    before = float(customer["balance"])
    after = before + amount if kind == "CASH_IN" else before - amount
    if after < 0:
        raise InputError("Not enough money in the wallet.")
    r_before = float(recipient["balance"]) if recipient else 0.0
    hist, now = database.history_features(customer["id"], counterparty), time.time()
    model_input = {
        "source": settings.WALLET_MODEL_SOURCE, "txn_type": kind,
        "counterparty_type": "Customer" if recipient else "Merchant_or_Agent", "amount": amount,
        "sender_balance_before": before, "sender_balance_after": after, "recipient_balance_before": r_before,
        "recipient_balance_after": r_before + amount if recipient else 0.0, "hour_of_day": datetime.now(timezone.utc).hour,
        "sender_hours_since_last": round((now - hist["last_ts"]) / 3600, 2) if hist["last_ts"] else -1,
        **{k: hist[k] for k in ("sender_prior_txn_count", "sender_prior_mean_amount", "pair_prior_txn_count",
                                "recipient_prior_txn_count")},
    }
    return model_input, recipient, counterparty, now


def check(phone: str, kind: str, amount, counterparty: str) -> tuple[dict, dict]:
    """Staff check: score a transaction for a customer without moving any money."""
    customer = database.get_customer(phone=normalise_phone(phone))
    if customer is None:
        raise InputError("No customer has that phone number.")
    model_input = prepare(customer, kind, amount, counterparty)[0]
    return model_input, predict_transaction(model_input, input_format="harmonised")


def transact(customer_id: int, kind: str, amount, counterparty: str, pin: "str | None" = None) -> dict:
    """Validate, score and post one wallet transaction. `pin` is None only for authenticated API callers."""
    customer = database.get_customer(customer_id)
    if customer is None:
        raise InputError("Account not found.")
    if pin is not None and not auth.verify_password(pin, customer["pin_hash"]):
        raise InputError("Wrong PIN. Please try again.")
    model_input, recipient, counterparty, now = prepare(customer, kind, amount, counterparty)
    try:
        result = predict_transaction(model_input, input_format="harmonised")
        flagged = result["prediction"] == "FRAUD"
        reason = f"Risk {result['risk_percent']}% is at or above the {result['threshold_percent']}% review threshold."
    except Exception:  # never lose money movement because scoring failed: send it to an analyst instead
        logger.exception("Wallet transaction could not be scored")
        result, flagged, reason = {}, True, "Could not be scored automatically; check manually."
    txn = {
        "reference_id": f"TXN-{uuid.uuid4().hex[:10].upper()}", "customer_id": customer_id, "kind": kind,
        "counterparty": counterparty, "recipient_id": recipient["id"] if recipient else None, "amount": model_input["amount"],
        "sender_before": model_input["sender_balance_before"], "sender_after": model_input["sender_balance_after"],
        "recipient_before": model_input["recipient_balance_before"],
        "recipient_after": model_input["recipient_balance_after"], "hour": model_input["hour_of_day"], "ts": now,
        "status": "Under review" if flagged else "Completed", "label": result.get("prediction"),
        "risk": result.get("fraud_probability"), "model_version": result.get("model_version"),
        "model_variant": result.get("model_variant"), "decision_threshold": result.get("decision_threshold"),
        "input_data": json.dumps(model_input), "explanation": json.dumps(result.get("explanation")),
    }
    txn["id"] = database.post_transaction(txn, flagged, reason)
    return txn
