"""
Explainable AI using SHAP.

RandomForestClassifier is a tree ensemble, so shap.TreeExplainer gives exact
Shapley values efficiently (no background sampling needed). This module
produces two kinds of explanation:

- Global: which features drive fraud predictions across the whole test set
  (used on the dashboard / training summary).
- Local: which features drove one specific transaction's prediction (shown
  on the results page right after a /predict call).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import shap

from app.utils import pretty_name


def _fraud_class_shap_values(shap_values) -> np.ndarray:
    """Normalize SHAP's output (which varies across versions/estimators) to
    a single (n_samples, n_features) array of contributions toward the
    "fraud" (class 1) prediction."""
    if isinstance(shap_values, list):
        # Older SHAP: one array per class.
        return np.asarray(shap_values[1] if len(shap_values) > 1 else shap_values[0])
    arr = np.asarray(shap_values)
    if arr.ndim == 3:
        # Newer SHAP: (n_samples, n_features, n_classes)
        return arr[:, :, 1]
    return arr


def _impact_level(value: float, max_value: float) -> str:
    if max_value <= 0:
        return "Low"
    ratio = value / max_value
    if ratio >= 0.66:
        return "High"
    if ratio >= 0.33:
        return "Medium"
    return "Low"


def compute_global_shap(
    pipeline,
    X_sample: pd.DataFrame,
    feature_columns: list[str],
    categorical_features: list[str],
    top_n: int = 5,
) -> list[dict]:
    """Rank features by mean absolute SHAP contribution across a sample of
    transactions (typically the held-out test set from training)."""
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    X_transformed = preprocessor.transform(X_sample[feature_columns])
    explainer = shap.TreeExplainer(classifier)
    raw_shap_values = explainer.shap_values(X_transformed)
    fraud_shap = _fraud_class_shap_values(raw_shap_values)

    mean_abs_importance = np.abs(fraud_shap).mean(axis=0)
    ranked = sorted(zip(feature_columns, mean_abs_importance), key=lambda pair: pair[1], reverse=True)
    ranked = ranked[:top_n]
    max_importance = ranked[0][1] if ranked else 1.0

    return [
        {
            "feature": pretty_name(name),
            "importance": round(float(value), 4),
            "impact": _impact_level(value, max_importance),
        }
        for name, value in ranked
    ]


def explain_instance(
    pipeline,
    X_row: pd.DataFrame,
    feature_columns: list[str],
    categorical_features: list[str],
    top_n: int = 5,
) -> list[dict]:
    """Explain a single transaction's prediction: which features pushed the
    model toward or away from flagging it as fraud."""
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    X_transformed = preprocessor.transform(X_row[feature_columns])
    explainer = shap.TreeExplainer(classifier)
    raw_shap_values = explainer.shap_values(X_transformed)
    fraud_shap = _fraud_class_shap_values(raw_shap_values)[0]  # single row

    raw_values = X_row.iloc[0]
    ranked_idx = np.argsort(np.abs(fraud_shap))[::-1][:top_n]

    explanations = []
    for idx in ranked_idx:
        name = feature_columns[idx]
        contribution = float(fraud_shap[idx])
        display_value = raw_values[name]
        if name in categorical_features:
            value_str = str(display_value)
        else:
            value_str = f"{float(display_value):.2f}"
        explanations.append(
            {
                "feature": pretty_name(name),
                "value": value_str,
                "shap_value": round(contribution, 4),
                "direction": "increases fraud risk" if contribution > 0 else "decreases fraud risk",
            }
        )
    return explanations
