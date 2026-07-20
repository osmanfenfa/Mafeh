"""
Fraud prediction module: loads the persisted pipeline for whichever schema
is currently "active" (see settings.get_active_schema_name(), set by
train.py) and scores a single transaction, returning a label, confidence
score, and local SHAP explanation for that prediction.

Training happens out-of-process (python train.py), so the cache here is
invalidated by checking the active schema name and the model file's mtime
rather than an explicit reset call -- a freshly (re)trained model is picked
up on the next prediction without restarting the web server.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from app.config import settings
from app.explain import explain_instance
from app.utils import DatasetSchema, build_feature_row, engineer_features, get_schema

_schema_cache: DatasetSchema | None = None
_schema_cache_name: str | None = None

_model_cache = None
_model_cache_name: str | None = None
_model_cache_version: int | None = None
_model_mtime: float | None = None

_NOT_TRAINED_MESSAGE = (
    "No trained model found. Run `python train.py` from the project root to train one "
    "from the CSV datasets in data/."
)


def load_active_schema() -> DatasetSchema:
    global _schema_cache, _schema_cache_name
    active_name = settings.get_active_schema_name()
    if active_name is None:
        raise FileNotFoundError(_NOT_TRAINED_MESSAGE)
    if _schema_cache is None or active_name != _schema_cache_name:
        _schema_cache = get_schema(active_name)
        _schema_cache_name = active_name
    return _schema_cache


def load_model():
    global _model_cache, _model_cache_name, _model_cache_version, _model_mtime
    active_name = settings.get_active_schema_name()
    if active_name is None or not settings.is_trained(active_name):
        raise FileNotFoundError(_NOT_TRAINED_MESSAGE)

    version = settings.get_current_version(active_name)
    model_path = settings.model_path(active_name, version=version)
    mtime = model_path.stat().st_mtime

    if (
        _model_cache is None
        or active_name != _model_cache_name
        or version != _model_cache_version
        or mtime != _model_mtime
    ):
        import joblib

        _model_cache = joblib.load(model_path)
        _model_cache_name = active_name
        _model_cache_version = version
        _model_mtime = mtime
    return _model_cache


def predict_transaction(input_data: dict) -> dict:
    """Predict whether a single transaction is fraudulent.

    Prediction classes:
      0 = Legitimate
      1 = Fraud
    """
    schema = load_active_schema()
    pipeline = load_model()
    row = build_feature_row(schema, input_data)

    probabilities = pipeline.predict_proba(row)[0]
    predicted_class = int(np.argmax(probabilities))
    confidence = float(probabilities[predicted_class])

    top_features = explain_instance(
        pipeline, row, schema.feature_columns, list(schema.categorical_features)
    )

    return {
        "prediction": "Fraud" if predicted_class == 1 else "Legitimate",
        "prediction_class": predicted_class,
        "confidence": round(confidence, 4),
        "fraud_probability": round(float(probabilities[1]), 4),
        "top_features": top_features,
    }


def predict_batch(df: pd.DataFrame, schema: DatasetSchema) -> pd.DataFrame:
    """Score many transactions at once (used by POST /api/predict/batch).

    Vectorized over the whole batch via the pipeline's predict_proba rather
    than looping predict_transaction() per row -- fast even for thousands of
    rows -- but skips the per-row SHAP explanation predict_transaction()
    computes, since re-building a TreeExplainer per row would dominate
    runtime for a large batch. Returns a DataFrame aligned to df's row
    order with prediction / prediction_class / confidence / fraud_probability.
    """
    pipeline = load_model()
    engineered = engineer_features(df, schema)
    for col in schema.feature_columns:
        if col not in engineered.columns:
            engineered[col] = 0
    X = engineered[schema.feature_columns]

    probabilities = pipeline.predict_proba(X)
    predicted_classes = probabilities.argmax(axis=1)
    row_index = np.arange(len(df))

    return pd.DataFrame(
        {
            "prediction": np.where(predicted_classes == 1, "Fraud", "Legitimate"),
            "prediction_class": predicted_classes,
            "confidence": probabilities[row_index, predicted_classes].round(4),
            "fraud_probability": probabilities[:, 1].round(4),
        }
    )
