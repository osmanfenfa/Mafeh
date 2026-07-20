"""Pydantic response models used for typing and API documentation.

Note: /predict accepts raw form data (its fields vary by dataset schema --
see app/utils.py's DATASET_SCHEMAS) rather than a fixed request model, since
the same endpoint must support multiple transaction shapes (mobile_money,
paysim, ...).
"""
from typing import Optional

from pydantic import BaseModel


class TopFeature(BaseModel):
    feature: str
    importance: float
    impact: str


class PredictionResponse(BaseModel):
    prediction: str
    prediction_class: int
    confidence: float
    fraud_probability: float
    top_features: list[TopFeature]


class ConfusionMatrix(BaseModel):
    true_negative: int
    false_positive: int
    false_negative: int
    true_positive: int


class ModelMetrics(BaseModel):
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    confusion_matrix: ConfusionMatrix


class FairnessAttributeReport(BaseModel):
    demographic_parity_difference: Optional[float]
    equal_opportunity_difference: Optional[float]
    equalized_odds_difference: Optional[float]
    group_selection_rates: dict
    group_tpr: dict
    bias_detected: bool


class FairnessReport(BaseModel):
    threshold: float
    by_attribute: dict[str, FairnessAttributeReport]
    overall_bias_detected: bool


class DatasetStats(BaseModel):
    total_transactions: int
    fraud_count: int
    legitimate_count: int


class TrainingSummary(BaseModel):
    metrics: ModelMetrics
    fairness_report: FairnessReport
    shap_report: list[TopFeature]
    dataset_stats: DatasetStats
    trained_at: str
