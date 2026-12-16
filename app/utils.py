"""Pooled transaction schema, source harmonisation, feature engineering and pipelines.

PaySim and MoMTSim are mapped onto one harmonised column set so that a single
model can be trained on the pooled data. The `source` column is kept so every
result can also be reported per simulator.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder


class DatasetValidationError(ValueError):
    """A dataset cannot safely be used by the model."""


SOURCES = ("paysim", "momtsim")
SPLITS = ("train", "validation", "threshold", "test")
TXN_TYPES = ("CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER")
COUNTERPARTY_TYPES = ("Customer", "Merchant_or_Agent", "Bank")
AMOUNT_BANDS = ("Q1_lowest", "Q2", "Q3", "Q4", "Q5_highest")

# Source-native transaction names mapped to the shared vocabulary.
TXN_TYPE_MAP = {"DEPOSIT": "CASH_IN", "WITHDRAWAL": "CASH_OUT"}

# Fields known before a transfer is authorised (pre-authorisation task).
PRE_AUTH_NUMERIC = ("amount", "hour_of_day", "sender_balance_before", "amount_to_sender_balance")
PRE_AUTH_CATEGORICAL = ("source", "txn_type", "counterparty_type")
# Fields that only exist after the transaction has been processed.
POST_TXN_NUMERIC = (
    "sender_balance_after", "recipient_balance_before", "recipient_balance_after",
    "sender_balance_change", "recipient_balance_change",
    "sender_balance_error", "recipient_balance_error",
)
# Account history from strictly earlier steps (stored in the pooled dataset; supplied by the
# caller's history store at prediction time). Known before authorisation.
HISTORY_INPUT_COLUMNS = (
    "sender_prior_txn_count", "sender_hours_since_last", "sender_prior_mean_amount",
    "pair_prior_txn_count", "recipient_prior_txn_count",
)
HISTORY_DEFAULTS = {"sender_prior_txn_count": 0.0, "sender_hours_since_last": -1.0, "sender_prior_mean_amount": 0.0,
                    "pair_prior_txn_count": 0.0, "recipient_prior_txn_count": 0.0}
HISTORY_NUMERIC = (
    "sender_prior_txn_count", "sender_hours_since_last", "amount_to_sender_prior_mean",
    "pair_prior_txn_count", "recipient_prior_txn_count",
)

OPERATIONAL_GROUPS = ("txn_type", "counterparty_type", "amount_band", "source")
SIM_DEMOGRAPHIC_ATTRIBUTES = ("sex", "residence", "income_band")
SIM_SCENARIOS = ("simA", "simB", "simC")
SIM_DEMOGRAPHIC_COLUMNS = tuple(f"{s}_{a}" for s in SIM_SCENARIOS for a in SIM_DEMOGRAPHIC_ATTRIBUTES)


@dataclass(frozen=True)
class FeatureSet:
    name: str
    description: str
    numeric: tuple[str, ...]
    categorical: tuple[str, ...]

    @property
    def columns(self) -> list[str]:
        return list(self.numeric + self.categorical)


FEATURE_SETS = {
    "post_transaction": FeatureSet(
        "post_transaction",
        "Post-transaction review: uses balances recorded after the transaction was processed.",
        PRE_AUTH_NUMERIC + POST_TXN_NUMERIC, PRE_AUTH_CATEGORICAL,
    ),
    "pre_authorisation": FeatureSet(
        "pre_authorisation",
        "Pre-authorisation: only fields available before the transfer is approved.",
        PRE_AUTH_NUMERIC, PRE_AUTH_CATEGORICAL,
    ),
    "post_transaction_history": FeatureSet(
        "post_transaction_history",
        "Post-transaction review plus account history from earlier steps.",
        PRE_AUTH_NUMERIC + POST_TXN_NUMERIC + HISTORY_NUMERIC, PRE_AUTH_CATEGORICAL,
    ),
    "pre_authorisation_history": FeatureSet(
        "pre_authorisation_history",
        "Pre-authorisation plus account history from earlier steps (history is known before approval).",
        PRE_AUTH_NUMERIC + HISTORY_NUMERIC, PRE_AUTH_CATEGORICAL,
    ),
}
# Each task picks its model from these feature sets on the validation split.
TASK_FEATURE_SETS = {
    "post_transaction": ("post_transaction", "post_transaction_history"),
    "pre_authorisation": ("pre_authorisation", "pre_authorisation_history"),
}

_HISTORY_FIELD_NOTE = "from the caller's transaction history; earlier hours only"
HISTORY_INPUT_FIELDS = (
    {"name": "sender_prior_txn_count", "label": f"Sender's earlier transactions ({_HISTORY_FIELD_NOTE})",
     "type": "number", "min": 0, "max": 10000000, "default": "0"},
    {"name": "sender_hours_since_last", "label": "Hours since the sender's previous transaction (-1 if none)",
     "type": "number", "min": -1, "max": 1000000, "default": "-1"},
    {"name": "sender_prior_mean_amount", "label": "Sender's average earlier amount (0 if none)",
     "type": "number", "step": "any", "min": 0, "max": 1000000000000, "default": "0"},
    {"name": "pair_prior_txn_count", "label": "Earlier transactions from this sender to this recipient",
     "type": "number", "min": 0, "max": 10000000, "default": "0"},
    {"name": "recipient_prior_txn_count", "label": "Earlier transactions received by the recipient",
     "type": "number", "min": 0, "max": 10000000, "default": "0"},
)

INPUT_FIELDS = (
    {"name": "reference_id", "label": "Reference ID (optional)", "type": "text", "max_length": 120},
    {"name": "source", "label": "Simulator format", "type": "select", "required": True, "options": list(SOURCES)},
    {"name": "txn_type", "label": "Transaction type", "type": "select", "required": True, "options": list(TXN_TYPES)},
    {"name": "counterparty_type", "label": "Counterparty type", "type": "select", "required": True,
     "options": list(COUNTERPARTY_TYPES)},
    {"name": "amount", "label": "Amount", "type": "number", "step": "any", "min": 0, "max": 1000000000000, "required": True},
    {"name": "sender_balance_before", "label": "Sender balance before", "type": "number", "step": "any", "min": -1000000000000, "max": 1000000000000, "default": "0"},
    {"name": "sender_balance_after", "label": "Sender balance after", "type": "number", "step": "any", "min": -1000000000000, "max": 1000000000000, "default": "0"},
    {"name": "recipient_balance_before", "label": "Recipient balance before", "type": "number", "step": "any", "min": -1000000000000, "max": 1000000000000, "default": "0"},
    {"name": "recipient_balance_after", "label": "Recipient balance after", "type": "number", "step": "any", "min": -1000000000000, "max": 1000000000000, "default": "0"},
    {"name": "hour_of_day", "label": "Hour of day (0-23)", "type": "number", "min": 0, "max": 23, "default": "12"},
    *HISTORY_INPUT_FIELDS,
)


@dataclass(frozen=True)
class PooledSchema:
    name: str = "pooled"
    display_name: str = "Pooled PaySim + MoMTSim (harmonised)"
    time_column: str = "step"
    target_column: str = "is_fraud"
    input_fields: tuple[dict, ...] = INPUT_FIELDS
    operational_groups: tuple[str, ...] = OPERATIONAL_GROUPS
    simulated_demographics: tuple[str, ...] = SIM_DEMOGRAPHIC_COLUMNS
    required_columns: tuple[str, ...] = field(default=(
        "source", "txn_type", "counterparty_type", "amount",
        "sender_balance_before", "sender_balance_after", "recipient_balance_before", "recipient_balance_after",
    ))

    @property
    def feature_columns(self) -> list[str]:
        return FEATURE_SETS["post_transaction"].columns

    @property
    def audit_group_features(self) -> tuple[str, ...]:
        return self.operational_groups


POOLED_SCHEMA = PooledSchema()

FEATURE_DISPLAY_NAMES = {
    "amount": "Transaction amount", "hour_of_day": "Hour of day", "source": "Simulator source",
    "txn_type": "Transaction type", "counterparty_type": "Counterparty type",
    "sender_balance_before": "Sender balance before", "sender_balance_after": "Sender balance after",
    "recipient_balance_before": "Recipient balance before", "recipient_balance_after": "Recipient balance after",
    "sender_balance_change": "Sender balance change", "recipient_balance_change": "Recipient balance change",
    "sender_balance_error": "Sender balance discrepancy", "recipient_balance_error": "Recipient balance discrepancy",
    "amount_to_sender_balance": "Amount relative to sender balance", "amount_band": "Amount band (within source)",
    "sender_prior_txn_count": "Sender's earlier transactions", "sender_hours_since_last": "Hours since sender's last transaction",
    "amount_to_sender_prior_mean": "Amount relative to sender's usual amount",
    "pair_prior_txn_count": "Earlier transfers to this recipient", "recipient_prior_txn_count": "Recipient's earlier incoming transactions",
    "simA_sex": "Simulated sex (scenario A)", "simA_residence": "Simulated residence (scenario A)",
    "simA_income_band": "Simulated income band (scenario A)", "simB_sex": "Simulated sex (scenario B)",
    "simB_residence": "Simulated residence (scenario B)", "simB_income_band": "Simulated income band (scenario B)",
    "simA_residence_x_sex": "Simulated residence x sex (scenario A)",
    "simB_residence_x_sex": "Simulated residence x sex (scenario B)",
    "simC_sex": "Simulated sex (scenario C)", "simC_residence": "Simulated residence (scenario C)",
    "simC_income_band": "Simulated income band (scenario C)", "simC_residence_x_sex": "Simulated residence x sex (scenario C)",
}

_TRUE = {"1", "1.0", "true", "yes", "fraud", "fraudulent"}
_FALSE = {"0", "0.0", "false", "no", "legit", "legitimate", "not fraud", "not_fraud"}


def normalize_target(values: pd.Series) -> pd.Series:
    """Convert common binary fraud labels to nullable integer 0/1 values."""
    def convert(value):
        if pd.isna(value):
            return np.nan
        label = str(value).strip().lower()
        if label in _TRUE:
            return 1
        if label in _FALSE:
            return 0
        try:
            number = int(float(label))
            return number if number in (0, 1) else np.nan
        except ValueError:
            return np.nan
    return values.map(convert).astype("Int64")


def pretty_name(name: str) -> str:
    return FEATURE_DISPLAY_NAMES.get(name, name.replace("_", " ").title())


def get_schema(name: str = "pooled") -> PooledSchema:
    if name != "pooled":
        raise DatasetValidationError(f"Unsupported dataset schema: {name}")
    return POOLED_SCHEMA


# --------------------------------------------------------------------------
# Raw source -> harmonised columns
# --------------------------------------------------------------------------
RAW_COLUMNS = {
    "paysim": {
        "step": "step", "type": "source_txn_type", "amount": "amount",
        "nameOrig": "sender_id", "nameDest": "recipient_id",
        "oldbalanceOrg": "sender_balance_before", "newbalanceOrig": "sender_balance_after",
        "oldbalanceDest": "recipient_balance_before", "newbalanceDest": "recipient_balance_after",
        "isFraud": "is_fraud",
    },
    "momtsim": {
        "step": "step", "transactionType": "source_txn_type", "amount": "amount",
        "initiator": "sender_id", "recipient": "recipient_id",
        "oldBalInitiator": "sender_balance_before", "newBalInitiator": "sender_balance_after",
        "oldBalRecipient": "recipient_balance_before", "newBalRecipient": "recipient_balance_after",
        "isFraud": "is_fraud",
    },
}


def detect_raw_source(columns) -> str | None:
    names = set(columns)
    return next((source for source, mapping in RAW_COLUMNS.items() if set(mapping) - {"isFraud"} <= names), None)


def counterparty_from_recipient(recipient: pd.Series, source: str) -> pd.Series:
    """PaySim: M=merchant, C=customer. MoMTSim: 16 digits=customer, NN-NNNNNNN=merchant/agent, B..=bank."""
    text = recipient.astype("string").fillna("")
    if source == "paysim":
        return pd.Series(np.where(text.str.startswith("M"), "Merchant_or_Agent", "Customer"), index=recipient.index)
    result = np.where(text.str.startswith("B"), "Bank",
                      np.where(text.str.contains("-", regex=False), "Merchant_or_Agent", "Customer"))
    return pd.Series(result, index=recipient.index)


def harmonize_raw(raw: pd.DataFrame, source: str) -> pd.DataFrame:
    """Rename a raw PaySim/MoMTSim frame to the shared schema (keeps raw IDs for tokenising)."""
    mapping = {k: v for k, v in RAW_COLUMNS[source].items() if k in raw}
    frame = raw[list(mapping)].rename(columns=mapping)
    frame["source"] = source
    frame["source_txn_type"] = frame["source_txn_type"].astype(str).str.strip().str.upper()
    frame["txn_type"] = frame["source_txn_type"].replace(TXN_TYPE_MAP)
    frame["counterparty_type"] = counterparty_from_recipient(frame.get("recipient_id", pd.Series("", index=frame.index)), source)
    if "is_fraud" in frame:
        frame["is_fraud"] = normalize_target(frame["is_fraud"])
    return frame


def account_token(ids: pd.Series, source: str, salt: str) -> pd.Series:
    """Salted, source-scoped pseudonymous account token (16 hex characters)."""
    key = hashlib.sha256(f"{salt}:{source}".encode()).hexdigest()[:16]
    hashed = pd.util.hash_array(ids.astype(str).to_numpy(dtype=object), hash_key=key, categorize=True)
    return pd.Series([f"{value:016x}" for value in hashed], index=ids.index)


def engineer_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Add derived balance features to a harmonised frame; does not touch the target."""
    df = frame.copy()
    for name in ("amount", "sender_balance_before", "sender_balance_after",
                 "recipient_balance_before", "recipient_balance_after", "hour_of_day", "step"):
        if name in df:
            df[name] = pd.to_numeric(df[name], errors="coerce")
    if "hour_of_day" not in df:
        df["hour_of_day"] = df["step"] % 24 if "step" in df else 12.0
    df["sender_balance_change"] = df["sender_balance_before"] - df["sender_balance_after"]
    df["recipient_balance_change"] = df["recipient_balance_after"] - df["recipient_balance_before"]
    df["sender_balance_error"] = df["sender_balance_before"] - df["amount"] - df["sender_balance_after"]
    df["recipient_balance_error"] = df["recipient_balance_before"] + df["amount"] - df["recipient_balance_after"]
    df["amount_to_sender_balance"] = df["amount"] / (df["sender_balance_before"].clip(lower=0) + 1.0)
    # Missing history means "no earlier transaction on record" (see HISTORY_DEFAULTS).
    for name, default in HISTORY_DEFAULTS.items():
        df[name] = pd.to_numeric(df[name], errors="coerce").fillna(default) if name in df else default
    no_history = df["sender_prior_txn_count"] <= 0
    df.loc[no_history, "sender_hours_since_last"] = -1.0
    df.loc[no_history, "sender_prior_mean_amount"] = 0.0
    df["amount_to_sender_prior_mean"] = np.where(
        no_history, -1.0, df["amount"] / df["sender_prior_mean_amount"].clip(lower=0.01))
    for name in PRE_AUTH_CATEGORICAL:
        df[name] = df.get(name, pd.Series("unknown", index=df.index)).fillna("unknown").astype(str).str.strip()
    df["txn_type"] = df["txn_type"].str.upper().replace(TXN_TYPE_MAP)
    return df


def build_feature_row(input_data: dict, feature_set: str = "post_transaction") -> pd.DataFrame:
    row = engineer_features(pd.DataFrame([input_data]))
    return row.reindex(columns=FEATURE_SETS[feature_set].columns)


def build_preprocessor(feature_set: FeatureSet) -> ColumnTransformer:
    return ColumnTransformer([
        ("numeric", SimpleImputer(strategy="median"), list(feature_set.numeric)),
        ("categorical", Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
            ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
        ]), list(feature_set.categorical)),
    ], remainder="drop", verbose_feature_names_out=False)


def build_pipeline(feature_set: FeatureSet, estimator) -> Pipeline:
    return Pipeline([("preprocessor", build_preprocessor(feature_set)), ("classifier", estimator)])


# --------------------------------------------------------------------------
# Prediction input formats: PaySim, MoMTSim (source column names) or harmonised
# --------------------------------------------------------------------------
_MONEY = {"type": "number", "step": "any", "min": 0, "max": 1000000000000, "default": "0"}
# Balances may be negative: about 2.6% of MoMTSim transactions involve an overdrawn sender account
# (fraud rate 12.8% among them), and the model was trained on those rows, so the API must accept them.
_BALANCE = {**_MONEY, "min": -1000000000000}

PAYSIM_INPUT_FIELDS = (
    {"name": "reference_id", "label": "Reference ID (optional)", "type": "text", "max_length": 120},
    {"name": "type", "label": "type (transaction type)", "type": "select", "required": True,
     "options": ["CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"]},
    {"name": "amount", "label": "amount", **_MONEY, "required": True},
    {"name": "oldbalanceOrg", "label": "oldbalanceOrg (sender balance before)", **_BALANCE},
    {"name": "newbalanceOrig", "label": "newbalanceOrig (sender balance after)", **_BALANCE},
    {"name": "oldbalanceDest", "label": "oldbalanceDest (recipient balance before)", **_BALANCE},
    {"name": "newbalanceDest", "label": "newbalanceDest (recipient balance after)", **_BALANCE},
    {"name": "nameDest_type", "label": "nameDest type (recipient account)", "type": "select", "required": True,
     "options": ["Customer (C...)", "Merchant (M...)"]},
    {"name": "step", "label": "step (hour of the simulation)", "type": "number", "min": 0, "max": 100000, "default": "1"},
    *HISTORY_INPUT_FIELDS,
)

MOMTSIM_INPUT_FIELDS = (
    {"name": "reference_id", "label": "Reference ID (optional)", "type": "text", "max_length": 120},
    {"name": "transactionType", "label": "transactionType", "type": "select", "required": True,
     "options": ["DEPOSIT", "WITHDRAWAL", "DEBIT", "PAYMENT", "TRANSFER"]},
    {"name": "amount", "label": "amount", **_MONEY, "required": True},
    {"name": "oldBalInitiator", "label": "oldBalInitiator (sender balance before)", **_BALANCE},
    {"name": "newBalInitiator", "label": "newBalInitiator (sender balance after)", **_BALANCE},
    {"name": "oldBalRecipient", "label": "oldBalRecipient (recipient balance before)", **_BALANCE},
    {"name": "newBalRecipient", "label": "newBalRecipient (recipient balance after)", **_BALANCE},
    {"name": "recipient_type", "label": "recipient type", "type": "select", "required": True,
     "options": ["Customer", "Merchant or agent", "Bank"]},
    {"name": "step", "label": "step (hour of the simulation)", "type": "number", "min": 0, "max": 100000, "default": "0"},
    *HISTORY_INPUT_FIELDS,
)

INPUT_FORMATS = {
    "paysim": {"label": "PaySim format", "fields": PAYSIM_INPUT_FIELDS},
    "momtsim": {"label": "MoMTSim format", "fields": MOMTSIM_INPUT_FIELDS},
    "harmonised": {"label": "Harmonised format", "fields": INPUT_FIELDS},
}

# How each model feature is named in each input format (used in explanations).
FORMAT_FIELD_NAMES = {
    "paysim": {"txn_type": "type", "amount": "amount", "sender_balance_before": "oldbalanceOrg",
               "sender_balance_after": "newbalanceOrig", "recipient_balance_before": "oldbalanceDest",
               "recipient_balance_after": "newbalanceDest", "counterparty_type": "nameDest type",
               "hour_of_day": "step (hour of day)", "source": "simulator format"},
    "momtsim": {"txn_type": "transactionType", "amount": "amount", "sender_balance_before": "oldBalInitiator",
                "sender_balance_after": "newBalInitiator", "recipient_balance_before": "oldBalRecipient",
                "recipient_balance_after": "newBalRecipient", "counterparty_type": "recipient type",
                "hour_of_day": "step (hour of day)", "source": "simulator format"},
    "harmonised": {"txn_type": "txn_type", "amount": "amount", "sender_balance_before": "sender_balance_before",
                   "sender_balance_after": "sender_balance_after", "recipient_balance_before": "recipient_balance_before",
                   "recipient_balance_after": "recipient_balance_after", "counterparty_type": "counterparty_type",
                   "hour_of_day": "hour_of_day", "source": "source"},
}


def to_harmonised(input_format: str, data: dict) -> dict:
    """Convert validated form/API input in any supported format to the model's harmonised fields."""
    def num(key, default=0.0):
        value = data.get(key, default)
        return float(value) if value not in ("", None) else float(default)

    if input_format == "harmonised":
        return dict(data)
    history = {name: num(name, default) for name, default in HISTORY_DEFAULTS.items()}
    if input_format == "paysim":
        return {
            **history,
            "reference_id": data.get("reference_id", ""), "source": "paysim",
            "txn_type": str(data["type"]).upper(),
            "counterparty_type": "Merchant_or_Agent" if str(data.get("nameDest_type", "")).startswith("Merchant") else "Customer",
            "amount": num("amount"), "sender_balance_before": num("oldbalanceOrg"),
            "sender_balance_after": num("newbalanceOrig"), "recipient_balance_before": num("oldbalanceDest"),
            "recipient_balance_after": num("newbalanceDest"), "hour_of_day": num("step", 1) % 24,
        }
    if input_format == "momtsim":
        recipient = {"Customer": "Customer", "Merchant or agent": "Merchant_or_Agent", "Bank": "Bank"}
        return {
            **history,
            "reference_id": data.get("reference_id", ""), "source": "momtsim",
            "txn_type": TXN_TYPE_MAP.get(str(data["transactionType"]).upper(), str(data["transactionType"]).upper()),
            "counterparty_type": recipient.get(str(data.get("recipient_type", "")), "Customer"),
            "amount": num("amount"), "sender_balance_before": num("oldBalInitiator"),
            "sender_balance_after": num("newBalInitiator"), "recipient_balance_before": num("oldBalRecipient"),
            "recipient_balance_after": num("newBalRecipient"), "hour_of_day": num("step", 0) % 24,
        }
    raise DatasetValidationError(f"Unknown input format: {input_format}")
