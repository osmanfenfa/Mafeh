"""
Fairness evaluation using Fairlearn.

Measures whether the fraud detection model treats groups defined by
sensitive attributes equitably, using three standard group-fairness
metrics. Which attributes count as "sensitive" is schema-dependent (see
app/utils.py's DATASET_SCHEMAS): gender/location for the illustrative
mobile-money schema, or transaction-type/counterparty-type for the
PaySim schema, which has no demographic fields.

- Demographic parity difference: gap in the rate transactions are flagged
  as fraud across groups. Large values mean one group is flagged far more
  often regardless of whether they actually committed fraud.
- Equal opportunity difference: gap in true positive rate (recall) across
  groups. Large values mean actual fraud is caught less reliably for one
  group than another.
- Equalized odds difference: the larger of the true-positive-rate gap and
  false-positive-rate gap across groups, a stricter combined check.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from fairlearn.metrics import (
    MetricFrame,
    demographic_parity_difference,
    equalized_odds_difference,
    false_positive_rate,
    selection_rate,
    true_positive_rate,
)

from app.config import settings


def _safe_round(value, ndigits=4):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return None
    return round(float(value), ndigits)


def _evaluate_attribute(y_true, y_pred, sensitive_values: pd.Series, threshold: float) -> dict:
    """Compute fairness metrics for a single sensitive attribute."""
    dp_diff = demographic_parity_difference(y_true, y_pred, sensitive_features=sensitive_values)

    metric_frame = MetricFrame(
        metrics={
            "true_positive_rate": true_positive_rate,
            "false_positive_rate": false_positive_rate,
            "selection_rate": selection_rate,
        },
        y_true=y_true,
        y_pred=y_pred,
        sensitive_features=sensitive_values,
    )
    tpr_by_group = metric_frame.by_group["true_positive_rate"]
    # Equal opportunity difference = spread in true-positive rate (recall)
    # between the best- and worst-served groups.
    eq_opportunity_diff = float(tpr_by_group.max() - tpr_by_group.min()) if len(tpr_by_group) else None

    try:
        eq_odds_diff = equalized_odds_difference(y_true, y_pred, sensitive_features=sensitive_values)
    except Exception:
        eq_odds_diff = None

    metrics_for_bias_check = [dp_diff, eq_opportunity_diff, eq_odds_diff]
    bias_detected = any(
        (m is not None) and not (isinstance(m, float) and np.isnan(m)) and abs(m) > threshold
        for m in metrics_for_bias_check
    )

    return {
        "demographic_parity_difference": _safe_round(dp_diff),
        "equal_opportunity_difference": _safe_round(eq_opportunity_diff),
        "equalized_odds_difference": _safe_round(eq_odds_diff),
        "group_selection_rates": {
            str(k): _safe_round(v) for k, v in metric_frame.by_group["selection_rate"].items()
        },
        "group_tpr": {str(k): _safe_round(v) for k, v in tpr_by_group.items()},
        "bias_detected": bool(bias_detected),
    }


def evaluate_fairness(
    y_true,
    y_pred,
    sensitive_df: pd.DataFrame,
    sensitive_features: list[str],
    threshold: float = None,
) -> dict:
    """Evaluate fairness across each of the given sensitive attributes.

    Returns a report with per-attribute metrics plus an overall bias flag,
    matching the shape expected by results.html / dashboard.html.
    """
    threshold = settings.FAIRNESS_THRESHOLD if threshold is None else threshold
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    by_attribute = {}
    for attribute in sensitive_features:
        if attribute not in sensitive_df.columns:
            continue
        try:
            by_attribute[attribute] = _evaluate_attribute(
                y_true, y_pred, sensitive_df[attribute].reset_index(drop=True), threshold
            )
        except Exception as exc:  # a single group with no positives, etc.
            by_attribute[attribute] = {
                "demographic_parity_difference": None,
                "equal_opportunity_difference": None,
                "equalized_odds_difference": None,
                "group_selection_rates": {},
                "group_tpr": {},
                "bias_detected": False,
                "error": str(exc),
            }

    overall_bias_detected = any(v.get("bias_detected") for v in by_attribute.values())

    return {
        "threshold": threshold,
        "by_attribute": by_attribute,
        "overall_bias_detected": overall_bias_detected,
    }
