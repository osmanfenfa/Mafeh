"""Compact response and report models for the research prototype."""
from pydantic import BaseModel, Field


class TopFeature(BaseModel):
    feature: str
    value: str | None = None
    shap_value: float | None = None
    direction: str | None = None
    importance: float | None = None
    impact: str | None = None


class PredictionResponse(BaseModel):
    prediction: str
    prediction_class: int
    confidence: float = Field(description="Complement of the fraud score for the predicted class; not validated confidence in label truth.")
    fraud_probability: float = Field(description="Model output for the fraud class; not Platt- or isotonic-calibrated.")
    decision_threshold: float
    model_version: int
    model_name: str
    top_features: list[TopFeature]
    explanation: str
    explanation_output_space: str


class ConfusionMatrix(BaseModel):
    true_negative: int
    false_positive: int
    false_negative: int
    true_positive: int


class ModelMetrics(BaseModel):
    threshold: float
    average_precision: float
    roc_auc: float | None
    brier_score: float
    accuracy: float
    precision: float
    recall: float
    f1_score: float
    confusion_matrix: ConfusionMatrix


class GroupMetrics(BaseModel):
    count: int
    positive_count: int
    selection_rate: float | None
    true_positive_rate: float | None
    false_positive_rate: float | None
    precision: float | None


class FairnessAttributeReport(BaseModel):
    selection_rate_difference: float | None
    true_positive_rate_difference: float | None
    equalized_odds_difference: float | None
    false_positive_rate_difference: float | None
    groups: dict[str, GroupMetrics]
    gap_exceeds_descriptive_threshold: bool


class FairnessReport(BaseModel):
    descriptive_review_cutoff: float
    by_attribute: dict[str, FairnessAttributeReport]
    overall_gap_exceeds_descriptive_threshold: bool
    demographic_attributes_observed: list[str]


class DatasetStats(BaseModel):
    total_transactions: int
    fraud_count: int
    legitimate_count: int


class TrainingSummary(BaseModel):
    schema_name: str
    version: int
    selected_model: str
    metrics: ModelMetrics
    fairness_report: FairnessReport
    model_comparison: dict
    feature_ablation: dict
    shap_report: list[TopFeature]
    dataset_stats: DatasetStats
    trained_at: str
