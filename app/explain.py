"""SHAP explanations with stated units, reference data and an additivity check.

Every member of a model is explained in the same unit - probability points of
the UNCALIBRATED model score.
Expected value + sum(contributions) is checked against the explained score.
Explanations describe the model's output; they are not causes of, or evidence
for, fraud.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from app.modeling import DecisionModel, TypewiseIsolationForest, member_weights, pipeline_members
from app.utils import pretty_name

ANOMALY_BACKGROUND_ROWS = 25
OUTPUT_UNITS = ("SHAP contribution to the UNCALIBRATED model score, in probability points (0-1 scale). "
                "Isotonic calibration and the decision threshold are applied after this score.")


def _fraud(values) -> np.ndarray:
    if isinstance(values, list):
        values = values[1] if len(values) > 1 else values[0]
    array = np.asarray(values, dtype=float)
    if array.ndim == 3:
        array = array[:, :, 1]
    return array.reshape(1, -1) if array.ndim == 1 else array

def _expected(value) -> float:
    array = np.atleast_1d(np.asarray(value, dtype=float))
    return float(array[1] if array.size > 1 else array[0])

class ModelExplainer:
    def __init__(self, decision_model: DecisionModel, background: pd.DataFrame):
        import shap  # imported here so prediction still works where shap's binaries are blocked
        self.decision_model = decision_model
        self.columns = decision_model.columns
        self.members = []
        for name, pipeline in pipeline_members(decision_model.model).items():
            preprocessor = pipeline.named_steps["preprocessor"]
            classifier = pipeline.named_steps["classifier"]
            background_matrix = preprocessor.transform(background[self.columns])
            if isinstance(classifier, TypewiseIsolationForest):
                predict = lambda m, c=classifier: c.predict_proba(m)[:, 1]
                explainer = shap.PermutationExplainer(predict, background_matrix[:ANOMALY_BACKGROUND_ROWS])
                method = (f"permutation SHAP, one antithetic permutation, {ANOMALY_BACKGROUND_ROWS} background rows "
                          "(type-wise Isolation Forest score)")
            elif isinstance(classifier, RandomForestClassifier):
                explainer = shap.TreeExplainer(classifier, feature_perturbation="tree_path_dependent")
                method = "path-dependent TreeSHAP (random forest output is a probability)"
            else:
                try:
                    explainer = shap.TreeExplainer(classifier, data=background_matrix, model_output="probability",
                                                   feature_perturbation="interventional")
                    method = "interventional TreeSHAP, model_output=probability"
                except Exception:
                    predict = lambda m, c=classifier: c.predict_proba(m)[:, 1]
                    explainer = shap.PermutationExplainer(predict, background_matrix)
                    method = "permutation SHAP on predict_proba (model-agnostic fallback)"
            self.members.append((name, preprocessor, explainer, method))
        self.weights = member_weights(decision_model.model)
        self.methods = {name: method for name, _, _, method in self.members}
        self.background_rows = int(len(background))

    def explain(self, frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Return (contributions [n, features], expected values [n]), weighted like the ensemble's scores."""
        contributions, expected, weights = [], [], []
        for name, preprocessor, explainer, _ in self.members:
            weights.append(self.weights[name])
            matrix = preprocessor.transform(frame[self.columns])
            if type(explainer).__name__ == "PermutationExplainer":
                # 2 * features + 1 evaluations = one forward and one backward pass (exactly additive).
                result = explainer(matrix, max_evals=2 * matrix.shape[1] + 1)
                contributions.append(np.asarray(result.values, dtype=float))
                expected.append(np.asarray(result.base_values, dtype=float).reshape(-1))
            else:
                contributions.append(_fraud(explainer.shap_values(matrix, check_additivity=False)))
                expected.append(np.full(len(frame), _expected(explainer.expected_value)))
        # Preprocessor output order equals numeric + categorical = self.columns.
        return np.average(contributions, axis=0, weights=weights), np.average(expected, axis=0, weights=weights)

    def additivity_error(self, frame: pd.DataFrame) -> np.ndarray:
        values, expected = self.explain(frame)
        return np.abs(expected + values.sum(axis=1) - self.decision_model.raw_score(frame))

def global_importance(explainer: ModelExplainer, frame: pd.DataFrame, top_n: int = 10) -> list[dict]:
    values, _ = explainer.explain(frame)
    importance = np.abs(values).mean(axis=0)
    ranked = sorted(zip(explainer.columns, importance), key=lambda pair: pair[1], reverse=True)[:top_n]
    maximum = float(ranked[0][1]) if ranked else 0.0
    return [{
        "feature": pretty_name(name), "feature_key": name, "importance": round(float(value), 6),
        "impact": "High" if maximum and value >= maximum * 0.66 else "Medium" if maximum and value >= maximum * 0.33 else "Low",
    } for name, value in ranked]

def explain_instance(explainer: ModelExplainer, row: pd.DataFrame, top_n: int = 6) -> dict:
    values, expected = explainer.explain(row)
    contributions = values[0]
    raw_score = float(explainer.decision_model.raw_score(row)[0])
    order = np.argsort(np.abs(contributions))[::-1]
    shown, hidden = order[:top_n], order[top_n:]
    items = []
    for index in shown:
        name = explainer.columns[index]
        value = row.iloc[0][name]
        try:
            value = f"{float(value):,.2f}"
        except (TypeError, ValueError):
            value = str(value)
        contribution = float(contributions[index])
        items.append({
            "feature": pretty_name(name), "value": value, "shap_value": round(contribution, 5),
            "direction": "raised the model score" if contribution > 0 else "lowered the model score",
        })
    other = float(contributions[hidden].sum()) if len(hidden) else 0.0
    raised = [item["feature"] for item in items if item["shap_value"] > 0][:2]
    lowered = [item["feature"] for item in items if item["shap_value"] < 0][:2]
    parts = []
    if raised:
        parts.append("The largest contributions raising the model score came from " + " and ".join(raised) + ".")
    if lowered:
        parts.append("Contributions lowering the score came from " + " and ".join(lowered) + ".")
    parts.append("These describe how the model reached its score, not why a transaction is or is not fraud. "
                 "A flag is a prompt for human review, not an accusation.")
    return {
        "top_features": items,
        "other_features_contribution": round(other, 5),
        "base_value": round(float(expected[0]), 5),
        "explained_raw_score": round(raw_score, 5),
        "additivity_error": round(abs(float(expected[0]) + float(contributions.sum()) - raw_score), 6),
        "summary": " ".join(parts),
        "output_space": OUTPUT_UNITS,
    }
