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


class TypewiseIsolationForest(ClassifierMixin, BaseEstimator):
    """One Isolation Forest per transaction kind (source x transaction type), so a row is scored as unusual
    for a transaction of its own kind rather than unusual among all transactions.

    Works on the preprocessed matrix; ``group_columns`` are the positions of the encoded source and
    transaction-type columns (set by fit_candidate). Kinds with too few rows, or unseen at fit time,
    fall back to one forest fitted on all rows. Scores are rank-preserving in [0, 1], not probabilities.
    """

    def __init__(self, group_columns=(), min_rows=200, n_estimators=200, max_samples=256, random_state=None,
                 n_jobs=None):
        self.group_columns = group_columns
        self.min_rows = min_rows
        self.n_estimators = n_estimators
        self.max_samples = max_samples
        self.random_state = random_state
        self.n_jobs = n_jobs

    def _scorer(self):
        return IsolationForestScorer(n_estimators=self.n_estimators, max_samples=self.max_samples,
                                     random_state=self.random_state, n_jobs=self.n_jobs)

    def _groups(self, X) -> dict[tuple, np.ndarray]:
        """Row positions for each kind of transaction in X."""
        if not self.group_columns:
            return {(): np.arange(len(X))}
        codes = X[:, list(self.group_columns)]
        kinds, inverse = np.unique(codes, axis=0, return_inverse=True)
        inverse = inverse.reshape(-1)
        return {tuple(kind): np.flatnonzero(inverse == i) for i, kind in enumerate(kinds)}

    def fit(self, X, y=None, sample_weight=None):
        X = np.asarray(X, dtype=float)
        weights = None if sample_weight is None else np.asarray(sample_weight)
        self.fallback_ = self._scorer().fit(X, sample_weight=weights)
        self.forests_ = {
            key: self._scorer().fit(X[rows], sample_weight=None if weights is None else weights[rows])
            for key, rows in self._groups(X).items() if len(rows) >= self.min_rows
        }
        self.classes_ = np.array([0, 1])
        return self

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        score = np.empty(len(X))
        for key, rows in self._groups(X).items():
            scorer = self.forests_.get(key, self.fallback_)
            score[rows] = scorer.predict_proba(X[rows])[:, 1]
        return np.column_stack([1 - score, score])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


class SoftVotingEnsemble(ClassifierMixin, BaseEstimator):
    """Weighted average of fitted pipelines' fraud scores (equal weights by default; no extra fitting).

    With an Isolation Forest member this is the supervised + anomaly hybrid: the anomaly score is
    rank-preserving, not a probability, so the blended score is only meaningful after calibration.
    """

    def __init__(self, members: dict[str, Pipeline], weights: dict[str, float] | None = None):
        self.members = members
        self.weights = weights
        self.classes_ = np.array([0, 1])

    def member_weights(self) -> dict[str, float]:
        weights = getattr(self, "weights", None) or {name: 1.0 for name in self.members}
        total = sum(weights.values())
        return {name: weights[name] / total for name in self.members}

    def predict_proba(self, X):
        weights = self.member_weights()
        score = np.sum([weights[name] * member.predict_proba(X)[:, 1] for name, member in self.members.items()], axis=0)
        return np.column_stack([1 - score, score])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def candidate_estimators(pos_weight: float, params: dict[str, dict] | None = None) -> dict:
    """Default hyperparameters, optionally overridden per family (e.g. by the validation search)."""
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier

    jobs = settings.MODEL_N_JOBS
    seed = settings.RANDOM_STATE
    params = params or {}
    return {
        "random_forest": RandomForestClassifier(
            n_estimators=settings.RF_N_ESTIMATORS, max_depth=settings.RF_MAX_DEPTH or 14,
            min_samples_leaf=5, class_weight="balanced_subsample", n_jobs=jobs, random_state=seed,
        ),
        "xgboost": XGBClassifier(**{
            "n_estimators": settings.XGB_N_ESTIMATORS, "max_depth": 6, "learning_rate": 0.08, "subsample": 0.8,
            "colsample_bytree": 0.8, "tree_method": "hist", "eval_metric": "aucpr", "scale_pos_weight": pos_weight,
            "n_jobs": jobs, "random_state": seed, **params.get("xgboost", {}),
        }),
        "lightgbm": LGBMClassifier(**{
            "n_estimators": settings.LGBM_N_ESTIMATORS, "learning_rate": 0.08, "num_leaves": 31,
            "class_weight": "balanced", "verbosity": -1, "n_jobs": jobs, "random_state": seed,
            **params.get("lightgbm", {}),
        }),
        "isolation_forest": IsolationForestScorer(n_estimators=200, random_state=seed, n_jobs=jobs),
        "isolation_forest_by_type": TypewiseIsolationForest(n_estimators=200, random_state=seed, n_jobs=jobs),
    }


# Anomaly members are fitted on legitimate rows only (novelty detection).
ANOMALY_MODELS = ("isolation_forest", "isolation_forest_by_type")
# Columns that define a "kind" of transaction for the type-wise Isolation Forest.
TYPEWISE_GROUP_COLUMNS = ("source", "txn_type")


# Random-search space for the boosted families. Trial 0 is always the default configuration,
# so the search can never pick something worse than the defaults on the validation split.
TUNING_SPACE = {
    "xgboost": {"n_estimators": [150, 300, 500], "max_depth": [4, 6, 8, 10], "learning_rate": [0.03, 0.05, 0.08, 0.15],
                "min_child_weight": [1, 5, 10], "subsample": [0.7, 0.8, 1.0], "colsample_bytree": [0.6, 0.8, 1.0]},
    "lightgbm": {"n_estimators": [150, 300, 500], "num_leaves": [15, 31, 63, 127], "learning_rate": [0.03, 0.05, 0.08, 0.15],
                 "min_child_samples": [20, 50, 100], "subsample": [0.7, 0.8, 1.0], "subsample_freq": [1],
                 "colsample_bytree": [0.6, 0.8, 1.0]},
}
HYBRID_WEIGHTS = (0.05, 0.1, 0.2, 0.3)


def tuning_trials(family: str, trials: int, seed: int) -> list[dict]:
    rng = np.random.default_rng(seed)
    space = TUNING_SPACE[family]
    configs = [{}]
    while len(configs) < trials:
        config = {key: values[int(rng.integers(len(values)))] for key, values in space.items()}
        if config not in configs:
            configs.append({k: (v.item() if hasattr(v, "item") else v) for k, v in config.items()})
    return configs


HYPERPARAMETER_NOTE = (
    "Random Forest uses fixed hyperparameters. XGBoost and LightGBM are tuned by seeded random search "
    "(TUNING_TRIALS configurations per family and feature set, trial 0 = defaults), each fitted on the train "
    "split and scored by macro-average PR-AUC on the validation split; the test split plays no part. "
    "Supervised models use balanced class weighting (RF balanced_subsample, LightGBM balanced, XGBoost "
    "scale_pos_weight = legitimate/fraud in the training sample). Isolation Forest never sees labels and is "
    "fitted on legitimate training rows only (novelty detection); the hybrid blends it into the soft-voting "
    "ensemble with a weight chosen on the validation split. A type-wise Isolation Forest fits one forest per "
    "source x transaction type on legitimate rows. The novelty-weighted ensemble blends Random Forest, the boosted "
    "models and the type-wise Isolation Forest with weights chosen by leave-one-fraud-type-out validation "
    "(validation and threshold rows only)."
)


def fit_candidate(name: str, estimator, feature_set: FeatureSet, X: pd.DataFrame, y, sample_weight=None) -> Pipeline:
    estimator = clone(estimator)
    if isinstance(estimator, TypewiseIsolationForest):
        # Preprocessed column order is numeric + categorical = feature_set.columns.
        estimator.set_params(group_columns=tuple(feature_set.columns.index(c) for c in TYPEWISE_GROUP_COLUMNS
                                                 if c in feature_set.columns))
    pipeline = build_pipeline(feature_set, estimator)
    if name in ANOMALY_MODELS:
        # Novelty detection: fitted on legitimate rows only, so fraud never shapes "normal".
        # Labels select the rows; they are not a training target. Weights pass through for reweighing.
        legit = np.asarray(y) == 0
        weights = None if sample_weight is None else np.asarray(sample_weight)[legit]
        return pipeline.fit(X.loc[legit], classifier__sample_weight=weights)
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


def member_weights(model) -> dict[str, float]:
    if isinstance(model, SoftVotingEnsemble):
        return model.member_weights()
    return {"model": 1.0}
