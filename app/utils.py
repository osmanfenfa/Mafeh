"""
Dataset schema registry + preprocessing helpers shared by the training
pipeline (app/models/train.py) and the prediction pipeline
(app/models/predict.py).

Four dataset schemas are supported out of the box:

- "mobile_money": the illustrative schema from the project spec
  (transaction_id, customer_id, amount, transaction_type, location,
  device_type, transaction_time, previous_transactions, customer_age,
  gender, is_fraud). Sensitive attributes: gender, location.

- "paysim": the real-world PaySim mobile money fraud dataset
  (step, type, amount, nameOrig, oldbalanceOrg, newbalanceOrig, nameDest,
  oldbalanceDest, newbalanceDest, isFraud[, isFlaggedFraud]). PaySim has no
  demographic fields, so fairness is evaluated across transaction-channel
  proxy groups instead (transaction type, counterparty type) -- fabricating
  gender/location for it would misrepresent the data.

- "xente": the Xente/Zindi Uganda mobile money fraud dataset (TransactionId,
  BatchId, AccountId, SubscriptionId, CustomerId, CurrencyCode, CountryCode,
  ProviderId, ProductId, ProductCategory, ChannelId, Amount, Value,
  TransactionStartTime, PricingStrategy, FraudResult). Also has no
  demographic fields; fairness proxy groups are ProviderId/ChannelId.

- "sl_mobile_money": a Sierra Leone mobile money synthetic dataset that
  *does* carry real demographic fields (sender_gender, province, ...), so
  it uses genuine gender/location-style sensitive attributes.

Since a single training run can only fit one feature space, CSVs that don't
share a schema are trained as *separate* models rather than forced into one:
group_datasets_by_schema() groups every CSV in data/ by its detected
schema, and the training CLI (train.py) fits one model per group, with
files that match no known schema skipped and reported. Whichever CSV a
prediction should use, detect_schema()/get_schema() identify or look up the
matching DatasetSchema, and the rest of the app (training, prediction,
fairness, explainability, and the predict form) adapts to it automatically.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder, StandardScaler

from app.config import settings


class DatasetValidationError(ValueError):
    """Raised when an uploaded CSV does not match a supported schema."""


@dataclass(frozen=True)
class DatasetSchema:
    name: str
    display_name: str
    # Columns a CSV must contain for this schema to be detected.
    required_columns: tuple[str, ...]
    # Subset of columns actually read from disk (keeps memory down on large files).
    read_columns: tuple[str, ...]
    numeric_features: tuple[str, ...]
    categorical_features: tuple[str, ...]
    sensitive_features: tuple[str, ...]
    target_column: str
    # pandas dtype hints applied when reading read_columns (perf on large CSVs).
    dtype_hints: dict = field(default_factory=dict)
    # Raw fields rendered on the /predict form: {name, label, type, options?, default?, help?}
    input_fields: tuple[dict, ...] = ()

    @property
    def feature_columns(self) -> list[str]:
        return list(self.numeric_features) + list(self.categorical_features)


DATASET_SCHEMAS: dict[str, DatasetSchema] = {
    "mobile_money": DatasetSchema(
        name="mobile_money",
        display_name="Mobile Money Transactions (demographic schema)",
        required_columns=(
            "transaction_id", "customer_id", "amount", "transaction_type", "location",
            "device_type", "transaction_time", "previous_transactions", "customer_age",
            "gender", "is_fraud",
        ),
        read_columns=(
            "amount", "transaction_type", "location", "device_type", "transaction_time",
            "previous_transactions", "customer_age", "gender", "is_fraud",
        ),
        numeric_features=("amount", "previous_transactions", "customer_age", "transaction_hour"),
        categorical_features=("transaction_type", "location", "device_type", "gender"),
        sensitive_features=("gender", "location"),
        target_column="is_fraud",
        input_fields=(
            {"name": "transaction_id", "label": "Transaction ID (optional)", "type": "text"},
            {"name": "customer_id", "label": "Customer ID (optional)", "type": "text"},
            {"name": "amount", "label": "Amount", "type": "number", "step": "0.01", "required": True},
            {"name": "transaction_type", "label": "Transaction Type", "type": "select",
             "options": ["deposit", "withdrawal", "transfer", "payment", "airtime"], "required": True},
            {"name": "location", "label": "Location", "type": "text", "required": True,
             "options": ["Kampala", "Nairobi", "Lagos", "Accra", "Kigali"]},
            {"name": "device_type", "label": "Device Type", "type": "select",
             "options": ["mobile_app", "ussd", "web", "agent"], "required": True},
            {"name": "transaction_time", "label": "Transaction Time", "type": "datetime-local"},
            {"name": "previous_transactions", "label": "Previous Transactions Count", "type": "number", "default": "0"},
            {"name": "customer_age", "label": "Customer Age", "type": "number", "required": True},
            {"name": "gender", "label": "Gender", "type": "select",
             "options": ["Male", "Female", "Other"], "required": True},
        ),
    ),
    "paysim": DatasetSchema(
        name="paysim",
        display_name="PaySim Synthetic Financial Dataset",
        required_columns=(
            "step", "type", "amount", "nameOrig", "oldbalanceOrg", "newbalanceOrig",
            "nameDest", "oldbalanceDest", "newbalanceDest", "isFraud",
        ),
        read_columns=(
            "step", "type", "amount", "nameDest", "oldbalanceOrg", "newbalanceOrig",
            "oldbalanceDest", "newbalanceDest", "isFraud",
        ),
        numeric_features=(
            "amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest",
            "balance_delta_orig", "balance_delta_dest", "error_balance_orig", "error_balance_dest",
            "transaction_hour",
        ),
        categorical_features=("type", "counterparty_type"),
        sensitive_features=("type", "counterparty_type"),
        target_column="isFraud",
        dtype_hints={
            "step": "int32",
            "type": "category",
            "amount": "float32",
            "oldbalanceOrg": "float32",
            "newbalanceOrig": "float32",
            "oldbalanceDest": "float32",
            "newbalanceDest": "float32",
            "isFraud": "int8",
        },
        input_fields=(
            {"name": "reference_id", "label": "Reference ID (optional)", "type": "text"},
            {"name": "amount", "label": "Amount", "type": "number", "step": "0.01", "required": True},
            {"name": "type", "label": "Transaction Type", "type": "select",
             "options": ["PAYMENT", "TRANSFER", "CASH_OUT", "CASH_IN", "DEBIT"], "required": True},
            {"name": "oldbalanceOrg", "label": "Sender Balance Before", "type": "number", "step": "0.01", "default": "0"},
            {"name": "newbalanceOrig", "label": "Sender Balance After", "type": "number", "step": "0.01", "default": "0"},
            {"name": "oldbalanceDest", "label": "Recipient Balance Before", "type": "number", "step": "0.01", "default": "0"},
            {"name": "newbalanceDest", "label": "Recipient Balance After", "type": "number", "step": "0.01", "default": "0"},
            {"name": "counterparty_type", "label": "Counterparty Type", "type": "select",
             "options": ["Customer", "Merchant"], "required": True},
            {"name": "hour_of_day", "label": "Hour of Day (0-23)", "type": "number", "default": "12"},
        ),
    ),
    "xente": DatasetSchema(
        name="xente",
        display_name="Xente Mobile Money Transactions (Uganda)",
        required_columns=(
            "TransactionId", "BatchId", "AccountId", "SubscriptionId", "CustomerId",
            "CurrencyCode", "CountryCode", "ProviderId", "ProductId", "ProductCategory",
            "ChannelId", "Amount", "Value", "TransactionStartTime", "PricingStrategy", "FraudResult",
        ),
        read_columns=(
            "ProviderId", "ProductCategory", "ChannelId", "Amount", "Value",
            "TransactionStartTime", "PricingStrategy", "FraudResult",
        ),
        numeric_features=("Amount", "Value", "transaction_hour"),
        categorical_features=("ProviderId", "ProductCategory", "ChannelId", "PricingStrategy"),
        # No demographic fields in this dataset -- evaluate fairness across
        # provider/channel segments instead of fabricating gender/location.
        sensitive_features=("ProviderId", "ChannelId"),
        target_column="FraudResult",
        input_fields=(
            {"name": "reference_id", "label": "Reference ID (optional)", "type": "text"},
            {"name": "Amount", "label": "Amount", "type": "number", "step": "0.01", "required": True},
            {"name": "ProviderId", "label": "Provider", "type": "select",
             "options": ["ProviderId_1", "ProviderId_2", "ProviderId_3", "ProviderId_4",
                         "ProviderId_5", "ProviderId_6"], "required": True},
            {"name": "ProductCategory", "label": "Product Category", "type": "select",
             "options": ["airtime", "data_bundles", "financial_services", "movies", "other",
                         "ticket", "transport", "tv", "utility_bill"], "required": True},
            {"name": "ChannelId", "label": "Channel", "type": "select",
             "options": ["ChannelId_1", "ChannelId_2", "ChannelId_3", "ChannelId_5"], "required": True},
            {"name": "PricingStrategy", "label": "Pricing Strategy", "type": "select",
             "options": ["0", "1", "2", "4"], "required": True},
            {"name": "TransactionStartTime", "label": "Transaction Time", "type": "datetime-local"},
        ),
    ),
    "sl_mobile_money": DatasetSchema(
        name="sl_mobile_money",
        display_name="Sierra Leone Mobile Money Transactions (synthetic)",
        required_columns=(
            "transaction_id", "step", "day", "hour", "day_of_week", "is_night", "provider",
            "transaction_type", "amount_sle", "channel", "device_type", "is_agent_assisted",
            "sender_id", "sender_age", "sender_gender", "location_type", "province", "district",
            "education_level", "income_band", "account_age_days", "sim_age_days", "sim_swap_recent",
            "recipient_id", "recipient_type", "recipient_is_new", "txn_count_last_hour",
            "txn_count_last_24h", "amount_deviation", "failed_pin_attempts", "isFlaggedFraud",
            "fraud_type", "isFraud",
        ),
        read_columns=(
            "hour", "provider", "transaction_type", "amount_sle", "channel", "device_type",
            "sender_age", "sender_gender", "province", "income_band", "account_age_days",
            "txn_count_last_24h", "amount_deviation", "isFraud",
        ),
        numeric_features=(
            "amount_sle", "sender_age", "account_age_days", "txn_count_last_24h",
            "amount_deviation", "transaction_hour",
        ),
        categorical_features=("provider", "transaction_type", "channel", "device_type", "province", "income_band", "sender_gender"),
        # Real demographic fields -- genuine gender/location fairness evaluation.
        sensitive_features=("sender_gender", "province"),
        target_column="isFraud",
        input_fields=(
            {"name": "reference_id", "label": "Reference ID (optional)", "type": "text"},
            {"name": "amount_sle", "label": "Amount (SLE)", "type": "number", "step": "0.01", "required": True},
            {"name": "provider", "label": "Provider", "type": "text", "required": True,
             "options": ["Orange Money", "Africell Money", "QMoney"]},
            {"name": "transaction_type", "label": "Transaction Type", "type": "select", "required": True,
             "options": ["AIRTIME", "CASH_IN", "CASH_OUT", "TRANSFER", "BILL_PAYMENT", "MERCHANT_PAYMENT"]},
            {"name": "channel", "label": "Channel", "type": "select", "required": True,
             "options": ["USSD", "agent", "app", "web"]},
            {"name": "device_type", "label": "Device Type", "type": "select", "required": True,
             "options": ["feature_phone", "smartphone", "web"]},
            {"name": "province", "label": "Province", "type": "select", "required": True,
             "options": ["Northern", "North West", "Southern", "Eastern", "Western Area"]},
            {"name": "income_band", "label": "Income Band", "type": "select", "required": True,
             "options": ["low", "medium", "high"]},
            {"name": "sender_gender", "label": "Sender Gender", "type": "select", "required": True,
             "options": ["M", "F"]},
            {"name": "sender_age", "label": "Sender Age", "type": "number", "required": True},
            {"name": "account_age_days", "label": "Account Age (days)", "type": "number", "default": "0"},
            {"name": "txn_count_last_24h", "label": "Transactions in Last 24h", "type": "number", "default": "0"},
            {"name": "amount_deviation", "label": "Amount Deviation from Usual", "type": "number", "default": "0"},
            {"name": "hour", "label": "Hour of Day (0-23)", "type": "number", "default": "12"},
        ),
    ),
    "momtsim": DatasetSchema(
        name="momtsim",
        display_name="MoMTSim Mobile Money Transaction Simulator",
        required_columns=(
            "step", "transactionType", "amount", "initiator", "oldBalInitiator", "newBalInitiator",
            "recipient", "oldBalRecipient", "newBalRecipient", "isFraud",
        ),
        read_columns=(
            "step", "transactionType", "amount", "recipient", "oldBalInitiator", "newBalInitiator",
            "oldBalRecipient", "newBalRecipient", "isFraud",
        ),
        numeric_features=(
            "amount", "oldBalInitiator", "newBalInitiator", "oldBalRecipient", "newBalRecipient",
            "balance_delta_initiator", "balance_delta_recipient",
            "error_balance_initiator", "error_balance_recipient",
            "transaction_hour",
        ),
        categorical_features=("transactionType", "counterparty_type"),
        # No demographic fields -- evaluate fairness across transaction-type
        # and counterparty-type proxy groups instead, same reasoning as PaySim.
        sensitive_features=("transactionType", "counterparty_type"),
        target_column="isFraud",
        dtype_hints={
            "step": "int32",
            "transactionType": "category",
            "amount": "float32",
            "oldBalInitiator": "float32",
            "newBalInitiator": "float32",
            "oldBalRecipient": "float32",
            "newBalRecipient": "float32",
            "isFraud": "int8",
        },
        input_fields=(
            {"name": "reference_id", "label": "Reference ID (optional)", "type": "text"},
            {"name": "amount", "label": "Amount", "type": "number", "step": "0.01", "required": True},
            {"name": "transactionType", "label": "Transaction Type", "type": "select",
             "options": ["PAYMENT", "TRANSFER", "DEBIT", "DEPOSIT", "WITHDRAWAL"], "required": True},
            {"name": "oldBalInitiator", "label": "Initiator Balance Before", "type": "number", "step": "0.01", "default": "0"},
            {"name": "newBalInitiator", "label": "Initiator Balance After", "type": "number", "step": "0.01", "default": "0"},
            {"name": "oldBalRecipient", "label": "Recipient Balance Before", "type": "number", "step": "0.01", "default": "0"},
            {"name": "newBalRecipient", "label": "Recipient Balance After", "type": "number", "step": "0.01", "default": "0"},
            {"name": "counterparty_type", "label": "Counterparty Type", "type": "select",
             "options": ["Customer", "Merchant"], "required": True},
            {"name": "hour_of_day", "label": "Hour of Day (0-23)", "type": "number", "default": "12"},
        ),
    ),
}

# Human-friendly labels used in SHAP explanations, fairness attribute headings, etc.
FEATURE_DISPLAY_NAMES = {
    "amount": "Transaction Amount",
    "previous_transactions": "Transaction Frequency",
    "customer_age": "Customer Age",
    "transaction_hour": "Time of Transaction",
    "transaction_type": "Transaction Type",
    "location": "Location",
    "device_type": "Device Type",
    "gender": "Gender",
    "type": "Transaction Type",
    "counterparty_type": "Counterparty Type",
    "oldbalanceOrg": "Sender Balance Before",
    "newbalanceOrig": "Sender Balance After",
    "oldbalanceDest": "Recipient Balance Before",
    "newbalanceDest": "Recipient Balance After",
    "balance_delta_orig": "Sender Balance Change",
    "balance_delta_dest": "Recipient Balance Change",
    "error_balance_orig": "Sender Balance Discrepancy",
    "error_balance_dest": "Recipient Balance Discrepancy",
    "ProviderId": "Provider",
    "ProductCategory": "Product Category",
    "ChannelId": "Channel",
    "PricingStrategy": "Pricing Strategy",
    "Amount": "Transaction Amount",
    "Value": "Transaction Value",
    "amount_sle": "Transaction Amount (SLE)",
    "provider": "Provider",
    "channel": "Channel",
    "province": "Province",
    "income_band": "Income Band",
    "sender_gender": "Sender Gender",
    "sender_age": "Sender Age",
    "account_age_days": "Account Age (Days)",
    "txn_count_last_24h": "Transactions (Last 24h)",
    "amount_deviation": "Amount Deviation",
    "transactionType": "Transaction Type",
    "oldBalInitiator": "Initiator Balance Before",
    "newBalInitiator": "Initiator Balance After",
    "oldBalRecipient": "Recipient Balance Before",
    "newBalRecipient": "Recipient Balance After",
    "balance_delta_initiator": "Initiator Balance Change",
    "balance_delta_recipient": "Recipient Balance Change",
    "error_balance_initiator": "Initiator Balance Discrepancy",
    "error_balance_recipient": "Recipient Balance Discrepancy",
}


def pretty_name(name: str) -> str:
    return FEATURE_DISPLAY_NAMES.get(name, name.replace("_", " ").title())


_TARGET_TRUE_VALUES = {"1", "yes", "true", "fraud", "fraudulent"}
_TARGET_FALSE_VALUES = {"0", "no", "false", "legit", "legitimate", "not fraud", "not_fraud"}


def normalize_target(series: pd.Series) -> pd.Series:
    """Coerce a fraud-label column (0/1, yes/no, Fraud/Legitimate, ...) to int 0/1."""

    def _coerce(value):
        if pd.isna(value):
            return np.nan
        text = str(value).strip().lower()
        if text in _TARGET_TRUE_VALUES:
            return 1
        if text in _TARGET_FALSE_VALUES:
            return 0
        try:
            return int(float(text))
        except ValueError:
            return np.nan

    return series.map(_coerce)


def validate_columns(df_columns: Iterable[str], required: Iterable[str]) -> None:
    missing = [c for c in required if c not in set(df_columns)]
    if missing:
        raise DatasetValidationError(f"Dataset is missing required column(s): {', '.join(missing)}")


def try_detect_schema(columns: Iterable[str]) -> DatasetSchema | None:
    """Identify which supported dataset schema a set of CSV columns matches,
    or None if it matches none of them (non-raising variant used when
    scanning a whole directory of CSVs that may not all be trainable)."""
    column_set = set(columns)
    for schema in DATASET_SCHEMAS.values():
        if set(schema.required_columns).issubset(column_set):
            return schema
    return None


def detect_schema(columns: Iterable[str]) -> DatasetSchema:
    """Identify which supported dataset schema a set of CSV columns matches."""
    schema = try_detect_schema(columns)
    if schema is not None:
        return schema
    expected = " OR ".join(
        f"{schema.display_name} ({', '.join(schema.required_columns)})"
        for schema in DATASET_SCHEMAS.values()
    )
    raise DatasetValidationError(
        f"Could not match this CSV to a supported schema. Expected one of: {expected}"
    )


def get_schema(name: str) -> DatasetSchema:
    try:
        return DATASET_SCHEMAS[name]
    except KeyError:
        raise DatasetValidationError(f"Unknown dataset schema '{name}'")


def group_datasets_by_schema(csv_paths: list[Path]) -> tuple[dict[str, list[Path]], list[Path]]:
    """Group CSVs under data/ by their detected schema so files that don't
    share a feature space can each contribute to their own model instead of
    blocking the whole run. Returns (schema_name -> paths, unmatched paths)."""
    groups: dict[str, list[Path]] = {}
    unmatched: list[Path] = []
    for path in csv_paths:
        columns = pd.read_csv(path, nrows=0).columns.tolist()
        schema = try_detect_schema(columns)
        if schema is None:
            unmatched.append(path)
        else:
            groups.setdefault(schema.name, []).append(path)
    return groups, unmatched


# --------------------------------------------------------------------------
# Feature engineering (schema-specific)
# --------------------------------------------------------------------------
def _fill_numeric(df: pd.DataFrame, columns: Iterable[str], default: float = 0.0) -> pd.DataFrame:
    df = df.copy()
    for col in columns:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            median = df[col].median()
            df[col] = df[col].fillna(median if pd.notna(median) else default)
        else:
            df[col] = default
    return df


def _fill_categorical(df: pd.DataFrame, columns: Iterable[str], default: str = "unknown") -> pd.DataFrame:
    df = df.copy()
    for col in columns:
        if col in df.columns:
            df[col] = df[col].fillna(default).astype(str).str.strip()
        else:
            df[col] = default
    return df


def _engineer_mobile_money(df: pd.DataFrame) -> pd.DataFrame:
    df = _fill_numeric(df, ["amount", "previous_transactions", "customer_age"])
    df = _fill_categorical(df, ["transaction_type", "location", "device_type", "gender"])

    if "transaction_time" in df.columns:
        hour = pd.to_datetime(df["transaction_time"], errors="coerce").dt.hour
    else:
        hour = pd.Series(np.nan, index=df.index)
    median_hour = hour.median()
    df["transaction_hour"] = hour.fillna(median_hour if pd.notna(median_hour) else 12)

    if "is_fraud" in df.columns:
        df["is_fraud"] = normalize_target(df["is_fraud"])
    return df


def _engineer_paysim(df: pd.DataFrame) -> pd.DataFrame:
    df = _fill_numeric(df, ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"])
    df = _fill_categorical(df, ["type"])

    df["balance_delta_orig"] = df["oldbalanceOrg"] - df["newbalanceOrig"]
    df["balance_delta_dest"] = df["newbalanceDest"] - df["oldbalanceDest"]
    df["error_balance_orig"] = df["oldbalanceOrg"] - df["amount"] - df["newbalanceOrig"]
    df["error_balance_dest"] = df["oldbalanceDest"] + df["amount"] - df["newbalanceDest"]

    if "counterparty_type" in df.columns:
        df["counterparty_type"] = df["counterparty_type"].fillna("Customer").astype(str).str.strip()
    elif "nameDest" in df.columns:
        prefix = df["nameDest"].astype(str).str[0]
        df["counterparty_type"] = prefix.map({"M": "Merchant", "C": "Customer"}).fillna("Customer")
    else:
        df["counterparty_type"] = "Customer"

    if "transaction_hour" in df.columns:
        hour_source = df["transaction_hour"]
    elif "hour_of_day" in df.columns:
        hour_source = df["hour_of_day"]
    elif "step" in df.columns:
        hour_source = df["step"]
    else:
        hour_source = pd.Series(12, index=df.index)
    df["transaction_hour"] = (pd.to_numeric(hour_source, errors="coerce").fillna(12) % 24).astype(float)

    if "isFraud" in df.columns:
        df["is_fraud"] = normalize_target(df["isFraud"])
    return df


def _engineer_xente(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["Amount"] = pd.to_numeric(df["Amount"], errors="coerce") if "Amount" in df.columns else np.nan
    df["Value"] = pd.to_numeric(df["Value"], errors="coerce") if "Value" in df.columns else np.nan
    # Value is defined as abs(Amount) in the source dataset; fall back to
    # that when it's missing (e.g. a single prediction that only asks for Amount).
    df["Value"] = df["Value"].fillna(df["Amount"].abs())

    df = _fill_numeric(df, ["Amount", "Value"])
    df = _fill_categorical(df, ["ProviderId", "ProductCategory", "ChannelId"])
    if "PricingStrategy" in df.columns:
        df["PricingStrategy"] = df["PricingStrategy"].fillna("0").astype(str).str.strip()
    else:
        df["PricingStrategy"] = "0"

    if "transaction_hour" in df.columns:
        hour_source = df["transaction_hour"]
    elif "TransactionStartTime" in df.columns:
        hour_source = pd.to_datetime(df["TransactionStartTime"], errors="coerce").dt.hour
    else:
        hour_source = pd.Series(np.nan, index=df.index)
    hour_source = pd.to_numeric(hour_source, errors="coerce")
    median_hour = hour_source.median()
    df["transaction_hour"] = hour_source.fillna(median_hour if pd.notna(median_hour) else 12)

    if "FraudResult" in df.columns:
        df["is_fraud"] = normalize_target(df["FraudResult"])
    return df


def _engineer_sl_mobile_money(df: pd.DataFrame) -> pd.DataFrame:
    df = _fill_numeric(df, ["amount_sle", "sender_age", "account_age_days", "txn_count_last_24h", "amount_deviation"])
    df = _fill_categorical(df, ["provider", "transaction_type", "channel", "device_type", "province", "income_band", "sender_gender"])

    if "hour" in df.columns:
        hour_source = df["hour"]
    elif "step" in df.columns:
        hour_source = df["step"]
    else:
        hour_source = pd.Series(12, index=df.index)
    df["transaction_hour"] = (pd.to_numeric(hour_source, errors="coerce").fillna(12) % 24).astype(float)

    if "isFraud" in df.columns:
        df["is_fraud"] = normalize_target(df["isFraud"])
    return df


def _engineer_momtsim(df: pd.DataFrame) -> pd.DataFrame:
    df = _fill_numeric(df, ["amount", "oldBalInitiator", "newBalInitiator", "oldBalRecipient", "newBalRecipient"])
    df = _fill_categorical(df, ["transactionType"])

    df["balance_delta_initiator"] = df["oldBalInitiator"] - df["newBalInitiator"]
    df["balance_delta_recipient"] = df["newBalRecipient"] - df["oldBalRecipient"]
    df["error_balance_initiator"] = df["oldBalInitiator"] - df["amount"] - df["newBalInitiator"]
    df["error_balance_recipient"] = df["oldBalRecipient"] + df["amount"] - df["newBalRecipient"]

    if "counterparty_type" in df.columns:
        df["counterparty_type"] = df["counterparty_type"].fillna("Customer").astype(str).str.strip()
    elif "recipient" in df.columns:
        # Merchant-style recipients look like "30-0000345" (hyphenated); a
        # plain numeric recipient is another customer (PaySim-equivalent of
        # the M.../C... prefix, just encoded differently in this dataset).
        df["counterparty_type"] = np.where(df["recipient"].astype(str).str.contains("-"), "Merchant", "Customer")
    else:
        df["counterparty_type"] = "Customer"

    if "transaction_hour" in df.columns:
        hour_source = df["transaction_hour"]
    elif "hour_of_day" in df.columns:
        hour_source = df["hour_of_day"]
    elif "step" in df.columns:
        hour_source = df["step"]
    else:
        hour_source = pd.Series(12, index=df.index)
    df["transaction_hour"] = (pd.to_numeric(hour_source, errors="coerce").fillna(12) % 24).astype(float)

    if "isFraud" in df.columns:
        df["is_fraud"] = normalize_target(df["isFraud"])
    return df


_ENGINEERS = {
    "mobile_money": _engineer_mobile_money,
    "paysim": _engineer_paysim,
    "xente": _engineer_xente,
    "sl_mobile_money": _engineer_sl_mobile_money,
    "momtsim": _engineer_momtsim,
}


def engineer_features(df: pd.DataFrame, schema: DatasetSchema) -> pd.DataFrame:
    """Add derived numeric/categorical columns and a normalized 'is_fraud'
    target column (when the raw target is present)."""
    try:
        engineer = _ENGINEERS[schema.name]
    except KeyError:
        raise DatasetValidationError(f"No feature engineering defined for schema '{schema.name}'")
    return engineer(df)


def build_feature_row(schema: DatasetSchema, input_data: dict) -> pd.DataFrame:
    """Turn a single transaction dict (e.g. from the /predict form) into a
    one-row DataFrame with exactly the columns the schema's pipeline expects."""
    raw_df = pd.DataFrame([input_data])
    engineered = engineer_features(raw_df, schema)
    for col in schema.feature_columns:
        if col not in engineered.columns:
            engineered[col] = 0
    return engineered[schema.feature_columns]


# --------------------------------------------------------------------------
# Model pipeline
# --------------------------------------------------------------------------
def build_pipeline(numeric_features: Iterable[str], categorical_features: Iterable[str]) -> Pipeline:
    """Construct the preprocessing + Random Forest classifier pipeline.

    OrdinalEncoder (with unknown-category handling) keeps one output column
    per categorical feature, so the transformed feature order exactly matches
    numeric_features + categorical_features -- this alignment is what lets
    explain.py map SHAP values back to human-readable feature names without
    extra bookkeeping.
    """
    numeric_features = list(numeric_features)
    categorical_features = list(categorical_features)
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            (
                "cat",
                OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1),
                categorical_features,
            ),
        ]
    )
    classifier = RandomForestClassifier(
        n_estimators=settings.RF_N_ESTIMATORS,
        max_depth=settings.RF_MAX_DEPTH,
        class_weight="balanced",  # fraud is typically a rare/minority class
        random_state=settings.RANDOM_STATE,
        n_jobs=-1,
    )
    return Pipeline(steps=[("preprocessor", preprocessor), ("classifier", classifier)])


def compute_metrics(y_true, y_pred) -> dict:
    """Compute standard classification metrics plus a confusion matrix."""
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
    )

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
    }
