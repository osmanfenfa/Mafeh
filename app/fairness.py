"""Group error-rate audits for operational groups and simulated demographic scenarios."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin

from app.config import settings


class Float64ProbabilityEstimator(ClassifierMixin, BaseEstimator):
    """Keep Fairlearn's randomized threshold predictions compatible with pandas 3.x."""

    def __init__(self, estimator):
        self.estimator = estimator

    def fit(self, X, y):
        return self

    def __sklearn_is_fitted__(self):
        return hasattr(self.estimator, "classes_")

    @property
    def classes_(self):
        return self.estimator.classes_

    def predict_proba(self, X):
        return np.asarray(self.estimator.predict_proba(X), dtype=np.float64)

    def predict(self, X):
        return self.estimator.predict(X)


def _divide(numerator: int, denominator: int) -> float | None:
    return float(numerator / denominator) if denominator else None


def _rounded(value):
    return round(float(value), 5) if value is not None and np.isfinite(value) else None


def _gap(values: list[float | None]) -> float | None:
    known = [float(value) for value in values if value is not None and np.isfinite(value)]
    return max(known) - min(known) if len(known) > 1 else None


def group_metrics(y_true, y_pred, groups: pd.Series) -> dict:
    """Return rates with numerator/denominator counts for each observed group."""
    y = np.asarray(y_true, dtype=int)
    predicted = np.asarray(y_pred, dtype=int)
    labels = groups.astype("string").fillna("unknown").to_numpy()
    result = {}
    for label in sorted(set(labels)):
        mask = labels == label
        positive = y[mask] == 1
        negative = ~positive
        flagged = predicted[mask] == 1
        tp = int((flagged & positive).sum())
        fp = int((flagged & negative).sum())
        fn = int((~flagged & positive).sum())
        tn = int((~flagged & negative).sum())
        result[str(label)] = {
            "count": int(mask.sum()),
            "positive_count": int(positive.sum()),
            "negative_count": int(negative.sum()),
            "predicted_positive_count": int(flagged.sum()),
            "true_positive": tp,
            "false_positive": fp,
            "false_negative": fn,
            "true_negative": tn,
            "selection_rate": _divide(tp + fp, int(mask.sum())),
            "true_positive_rate": _divide(tp, tp + fn),
            "false_positive_rate": _divide(fp, fp + tn),
            "precision": _divide(tp, tp + fp),
        }
    return result


PRIMARY_METRIC = "false_positive_rate_difference"
ATTRIBUTE_NOTES = {
    "operational": "Descriptive differences across transaction categories; operational strata, not demographic proxies.",
    "simulated_demographic": "SIMULATED groups (see data/pooled/manifest.json). Describes model behaviour under an "
                             "imposed construction; not evidence about Sierra Leonean customers.",
}


def attribute_type(name: str) -> str:
    return "simulated_demographic" if name.startswith("sim") else "operational"


def evaluate_attribute(y_true, y_pred, groups: pd.Series, threshold: float | None = None) -> dict:
    """Rate gaps with denominators. Primary: FPR gap (legitimate customers wrongly flagged).

    A gap above the cutoff is a prompt for review only; staying below it is not evidence of fairness.
    """
    threshold = settings.FAIRNESS_THRESHOLD if threshold is None else threshold
    by_group = group_metrics(y_true, y_pred, groups)
    selection_gap = _gap([row["selection_rate"] for row in by_group.values()])
    tpr_gap = _gap([row["true_positive_rate"] for row in by_group.values()])
    fpr_gap = _gap([row["false_positive_rate"] for row in by_group.values()])
    fpr_values = [row["false_positive_rate"] for row in by_group.values() if row["false_positive_rate"] is not None]
    measured = [gap for gap in (selection_gap, tpr_gap, fpr_gap) if gap is not None]
    return {
        "primary_metric": PRIMARY_METRIC,
        "selection_rate_difference": _rounded(selection_gap),
        "true_positive_rate_difference": _rounded(tpr_gap),
        "false_positive_rate_difference": _rounded(fpr_gap),
        "false_positive_rate_ratio": _rounded(max(fpr_values) / min(fpr_values)) if len(fpr_values) > 1 and min(fpr_values) > 0 else None,
        "equalized_odds_difference": _rounded(max((gap for gap in (tpr_gap, fpr_gap) if gap is not None), default=None)),
        "descriptive_review_cutoff": float(threshold),
        "gap_exceeds_descriptive_threshold": bool(any(gap > threshold for gap in measured)),
        "undefined_rates": {
            label: [name for name in ("true_positive_rate", "false_positive_rate", "precision") if row[name] is None]
            for label, row in by_group.items()
            if any(row[name] is None for name in ("true_positive_rate", "false_positive_rate", "precision"))
        },
        "small_groups": [label for label, row in by_group.items() if row["positive_count"] < 30],
        "groups": by_group,
    }


def evaluate_fairness(y_true, y_pred, group_frame: pd.DataFrame, group_features: list[str], threshold=None) -> dict:
    reports = {}
    for name in group_features:
        if name not in group_frame:
            continue
        report = evaluate_attribute(y_true, y_pred, group_frame[name], threshold)
        report["attribute_type"] = attribute_type(name)
        report["interpretation"] = ATTRIBUTE_NOTES[report["attribute_type"]]
        reports[name] = report
    return {
        "primary_metric": PRIMARY_METRIC,
        "descriptive_review_cutoff": settings.FAIRNESS_THRESHOLD if threshold is None else threshold,
        "by_attribute": reports,
        "overall_gap_exceeds_descriptive_threshold": any(r["gap_exceeds_descriptive_threshold"] for r in reports.values()),
        "demographic_attributes_observed": [],
        "simulated_demographic_attributes": [n for n in reports if attribute_type(n) == "simulated_demographic"],
        "interpretation": "No real demographic attributes exist in either source. Operational groups are transaction "
                          "strata; sim* attributes are simulated scenarios and are reported separately.",
    }


def reweighing_weights(y, groups: pd.Series) -> np.ndarray:
    """Kamiran-Calders weights w(g, y) = P(g) P(y) / P(g, y), from the train split only, mean-normalised."""
    frame = pd.DataFrame({"label": np.asarray(y, dtype=int), "group": groups.astype("string").fillna("unknown").to_numpy()})
    n = len(frame)
    group_rate = frame["group"].map(frame["group"].value_counts() / n)
    label_rate = frame["label"].map(frame["label"].value_counts() / n)
    joint_rate = frame.groupby(["group", "label"])["label"].transform("size") / n
    weights = (group_rate * label_rate / joint_rate).to_numpy(dtype=float)
    return weights / weights.mean()
