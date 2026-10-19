"""Model building blocks shared by training and serving (kept importable for unpickling)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.isotonic import IsotonicRegression
from sklearn.pipeline import Pipeline

from app.config import settings
from app.utils import FEATURE_SETS, FeatureSet, build_pipeline


class IsolationForestScorer(ClassifierMixin, BaseEstimator):
    """Unsupervised anomaly detector exposed through predict_proba.

    Fitted without labels; the anomaly score is min-max scaled using the
    training-score range, so the output is a rank-preserving score in [0, 1],
    not a probability. Isotonic calibration on validation data maps it to one.
    """

    def __init__(self, n_estimators=200, max_samples=256, random_state=None, n_jobs=None):
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.random_state = random_state
        self.n_jobs = n_jobs

    def fit(self, X, y=None, sample_weight=None):
        self.forest_ = IsolationForest(
            n_estimators=self.n_estimators, max_samples=self.max_samples,
            random_state=self.random_state, n_jobs=self.n_jobs,
        ).fit(X, sample_weight=sample_weight)
        raw = -self.forest_.score_samples(X)
        self.low_, self.high_ = float(np.min(raw)), float(np.max(raw))
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        raw = -self.forest_.score_samples(X)
        score = np.clip((raw - self.low_) / max(self.high_ - self.low_, 1e-12), 0, 1)
        return np.column_stack([1 - score, score])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class SoftVotingEnsemble(ClassifierMixin, BaseEstimator):
    """Equal-weight average of fitted pipelines' fraud scores (no extra fitting)."""

    def __init__(self, members: dict[str, Pipeline]):
        self.members = members
        self.classes_ = np.array([0, 1])

    def predict_proba(self, X):
        score = np.mean([member.predict_proba(X)[:, 1] for member in self.members.values()], axis=0)
        return np.column_stack([1 - score, score])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def candidate_estimators(pos_weight: float) -> dict:
    """Fixed hyperparameters (no tuning on any held-out split); comparable imbalance handling."""
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier

    jobs = settings.MODEL_N_JOBS
    seed = settings.RANDOM_STATE
    return {
        "random_forest": RandomForestClassifier(
            n_estimators=settings.RF_N_ESTIMATORS, max_depth=settings.RF_MAX_DEPTH or 14,
            min_samples_leaf=5, class_weight="balanced_subsample", n_jobs=jobs, random_state=seed,
        ),
        "xgboost": XGBClassifier(
            n_estimators=settings.XGB_N_ESTIMATORS, max_depth=6, learning_rate=0.08, subsample=0.8,
            colsample_bytree=0.8, tree_method="hist", eval_metric="aucpr", scale_pos_weight=pos_weight,
            n_jobs=jobs, random_state=seed,
        ),
        "lightgbm": LGBMClassifier(
            n_estimators=settings.LGBM_N_ESTIMATORS, learning_rate=0.08, num_leaves=31,
            class_weight="balanced", verbosity=-1, n_jobs=jobs, random_state=seed,
        ),
        "isolation_forest": IsolationForestScorer(n_estimators=200, random_state=seed, n_jobs=jobs),
    }


HYPERPARAMETER_NOTE = (
    "Fixed hyperparameters for every family (no search); one fit per candidate on the train split. "
    "Supervised models use balanced class weighting (RF balanced_subsample, LightGBM balanced, "
    "XGBoost scale_pos_weight = legitimate/fraud in the training sample). Isolation Forest ignores labels."
)


def fit_candidate(name: str, estimator, feature_set: FeatureSet, X: pd.DataFrame, y, sample_weight=None) -> Pipeline:
    pipeline = build_pipeline(feature_set, clone(estimator))
    if name == "isolation_forest":
        # Unsupervised: labels are not used. Weights are passed through for reweighing experiments.
        return pipeline.fit(X, classifier__sample_weight=sample_weight)
    if sample_weight is None:
        return pipeline.fit(X, y)
    return pipeline.fit(X, y, classifier__sample_weight=sample_weight)


@dataclass
class DecisionModel:
    """A fitted scorer + isotonic calibration (validation) + threshold (threshold split)."""

    name: str
    feature_set: str
    model: object
    calibrator: IsotonicRegression | None = None
    threshold: float = 0.5
    mitigation: str = "none"
    metadata: dict = field(default_factory=dict)

    @property
    def columns(self) -> list[str]:
        return FEATURE_SETS[self.feature_set].columns

    def raw_score(self, frame: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(frame[self.columns])[:, 1]

    def probability(self, frame: pd.DataFrame) -> np.ndarray:
        raw = self.raw_score(frame)
        return self.calibrator.predict(raw) if self.calibrator is not None else raw

    def decide(self, frame: pd.DataFrame) -> np.ndarray:
        return (self.probability(frame) >= self.threshold).astype(int)


def fit_isotonic(raw_scores, y) -> IsotonicRegression:
    return IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(np.asarray(raw_scores), np.asarray(y))


def pipeline_members(model) -> dict[str, Pipeline]:
    """Tree pipelines inside a model (one for a single model, several for the ensemble)."""
    if isinstance(model, SoftVotingEnsemble):
        return dict(model.members)
    return {"model": model}
