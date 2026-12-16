"""Load the current pooled model bundle and score transactions.

The bundle holds a default unmitigated `baseline` variant and, when trained,
a `reweighted` variant (Kamiran-Calders weights on a simulated attribute).
Neither variant takes group attributes as input.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from app.config import settings
from app.explain import ModelExplainer
from app.explain_text import explain_risk
from app.utils import POOLED_SCHEMA, PooledSchema, build_feature_row, engineer_features, to_harmonised

FRAUD, LEGITIMATE = "FRAUD", "LEGITIMATE"

_cache: dict = {}
_NOT_TRAINED = "No trained model found. Run `python scripts/build_pooled_dataset.py` then `python train.py`."


def load_active_schema() -> PooledSchema:
    if settings.get_active_schema_name() != POOLED_SCHEMA.name or not settings.is_trained(POOLED_SCHEMA.name):
        raise FileNotFoundError(_NOT_TRAINED)
    return POOLED_SCHEMA


def load_bundle() -> tuple[dict, dict, int]:
    load_active_schema()
    version = settings.get_current_version(POOLED_SCHEMA.name)
    path = settings.model_path(POOLED_SCHEMA.name, version)
    key = (version, path.stat().st_mtime)
    if _cache.get("key") != key:
        import joblib

        bundle = joblib.load(path)
        # Training used parallel trees; for one-row requests thread start-up costs
        # more than it saves, so serve each request on a single thread.
        from app.modeling import pipeline_members

        for dm in [*bundle["variants"].values(), bundle["pre_authorisation"]]:
            for pipeline in pipeline_members(dm.model).values():
                classifier = pipeline.named_steps["classifier"]
                if hasattr(classifier, "n_jobs"):
                    classifier.set_params(n_jobs=1)
        metadata_path = path.with_name("model_metadata.json")
        metadata = json.loads(metadata_path.read_text()) if metadata_path.exists() else {}
        try:
            explainers = {name: ModelExplainer(dm, bundle["background"]) for name, dm in bundle["variants"].items()}
        except ImportError:  # e.g. Windows Smart App Control blocking shap: score without explanations
            explainers = None
        _cache.update(key=key, bundle=bundle, metadata=metadata, explainers=explainers)
    return _cache["bundle"], _cache["metadata"], version


def load_model():
    """Backward-compatible accessor used by the API schema endpoint."""
    bundle, metadata, version = load_bundle()
    return bundle, metadata, version


def available_variants() -> list[str]:
    try:
        bundle, _, _ = load_bundle()
    except FileNotFoundError:
        return ["baseline"]
    return list(bundle["variants"])


def _variant(bundle: dict, name: str | None):
    name = name or bundle.get("default_variant", "baseline")
    if name not in bundle["variants"]:
        raise ValueError(f"Unknown model variant '{name}'. Available: {', '.join(bundle['variants'])}.")
    return name, bundle["variants"][name]


def predict_transaction(input_data: dict, variant: str | None = None, explain: bool = True,
                        input_format: str = "harmonised") -> dict:
    """Score one transaction entered in PaySim, MoMTSim or harmonised format."""
    bundle, _, version = load_bundle()
    name, dm = _variant(bundle, variant)
    harmonised = to_harmonised(input_format, input_data)
    row = build_feature_row(harmonised, dm.feature_set)
    probability = float(dm.probability(row)[0])
    predicted = int(probability >= dm.threshold)
    result = {
        "prediction": FRAUD if predicted else LEGITIMATE, "prediction_class": predicted,
        "risk_percent": round(probability * 100, 1),
        "fraud_probability": round(probability, 4),
        "confidence": round(probability if predicted else 1 - probability, 4),
        "decision_threshold": round(float(dm.threshold), 5),
        "threshold_percent": round(float(dm.threshold) * 100, 1),
        "input_format": input_format,
        "model_version": version, "model_variant": name,
    }
    if explain and _cache["explainers"]:
        contributions, expected = _cache["explainers"][name].explain(row)
        engineered = row.iloc[0].to_dict()
        engineered.update({k: v for k, v in harmonised.items() if k in ("source", "txn_type", "counterparty_type")})
        explanation = explain_risk(contributions[0], float(expected[0]), float(dm.raw_score(row)[0]), dm.calibrator,
                                   dm.columns, engineered, input_data, input_format)
        result["explanation"] = explanation
        result["top_features"] = [
            {"feature": f["field"], "value": f["value"], "shap_value": f["points"],
             "direction": "raised the fraud risk" if f["points"] > 0 else "lowered the fraud risk"}
            for f in explanation["factors"]
        ]
    return result


def predict_batch(frame: pd.DataFrame, variant: str | None = None) -> pd.DataFrame:
    bundle, _, version = load_bundle()
    name, dm = _variant(bundle, variant)
    engineered = engineer_features(frame).reindex(columns=dm.columns)
    probability = dm.probability(engineered)
    predicted = probability >= dm.threshold
    return pd.DataFrame({
        "prediction": np.where(predicted, FRAUD, LEGITIMATE),
        "prediction_class": predicted.astype(int),
        "confidence": np.where(predicted, probability, 1 - probability).round(4),
        "fraud_probability": probability.round(4), "risk_percent": (probability * 100).round(1),
        "decision_threshold": dm.threshold,
        "model_version": version, "model_variant": name,
    })
