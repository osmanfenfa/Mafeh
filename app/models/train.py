"""Train and evaluate the pooled PaySim + MoMTSim fraud model.

Protocol (each split has one role; see data/pooled/manifest.json):
  train      -> fit every candidate (RF, XGBoost, LightGBM, Isolation Forest) per feature set
  validation -> pick the model per task by macro-average (per-source) PR-AUC; fit isotonic calibration
  threshold  -> choose the F1-maximising threshold for the FINAL fitted model (no refit afterwards);
                fit Fairlearn ThresholdOptimizer
  test       -> evaluated once at the end; never used for any choice
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, confusion_matrix, f1_score,
    precision_recall_curve, precision_score, recall_score, roc_auc_score,
)

from app.config import settings
from app.explain import ModelExplainer, global_importance
from app.fairness import Float64ProbabilityEstimator, evaluate_attribute, evaluate_fairness, reweighing_weights
from app.modeling import (
    HYPERPARAMETER_NOTE, DecisionModel, SoftVotingEnsemble, candidate_estimators, fit_candidate, fit_isotonic,
)
from app.utils import (
    FEATURE_SETS, OPERATIONAL_GROUPS, POOLED_SCHEMA, SIM_DEMOGRAPHIC_COLUMNS, SOURCES, SPLITS,
    DatasetValidationError, engineer_features,
)

ENSEMBLE_MEMBERS = ("random_forest", "xgboost", "lightgbm")
INTERSECTIONS = {"simA_residence_x_sex": ("simA_residence", "simA_sex"),
                 "simB_residence_x_sex": ("simB_residence", "simB_sex")}
SENSITIVITY_THRESHOLDS = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def log(message: str) -> None:
    print(f"[{datetime.now().strftime('%H:%M:%S')}] {message}", flush=True)


# --------------------------------------------------------------------------
# Data loading
# --------------------------------------------------------------------------
def load_manifest() -> dict:
    path = settings.POOLED_DIR / "manifest.json"
    if not path.is_file():
        raise DatasetValidationError("Pooled dataset missing. Run `python scripts/build_pooled_dataset.py` first.")
    return json.loads(path.read_text(encoding="utf-8"))


def load_samples(manifest: dict) -> tuple[dict[str, pd.DataFrame], dict]:
    totals = {name: {"rows": 0, "fraud": 0} for name in SPLITS}
    for splits in manifest["splits_by_source"].values():
        for name, info in splits.items():
            totals[name]["rows"] += info["rows"]
            totals[name]["fraud"] += info["fraud"]
    caps = {"validation": settings.VALIDATION_ROWS, "threshold": settings.THRESHOLD_ROWS, "test": settings.TEST_ROWS}
    rates = {name: min(1.0, caps[name] / totals[name]["rows"]) for name in caps}
    rates["train"] = min(1.0, settings.TRAIN_LEGIT_ROWS / max(1, totals["train"]["rows"] - totals["train"]["fraud"]))
    rng = np.random.default_rng(settings.RANDOM_STATE)
    parts = {name: [] for name in SPLITS}
    dtypes = {"sender_token": str, "split": str, "source": str, "txn_type": str, "source_txn_type": str,
              "counterparty_type": str, "amount_band": str}
    log("Sampling pooled transactions")
    for chunk in pd.read_csv(settings.POOLED_DIR / "transactions.csv.gz", chunksize=500_000, dtype=dtypes):
        draw = rng.random(len(chunk))
        for name in SPLITS:
            in_split = (chunk["split"] == name).to_numpy()
            if not in_split.any():
                continue
            keep = in_split & (draw < rates[name])
            if name == "train":
                keep |= in_split & (chunk["is_fraud"].to_numpy() == 1)
            if keep.any():
                parts[name].append(chunk.loc[keep])
    samples = {name: pd.concat(parts[name], ignore_index=True) for name in SPLITS}

    log("Joining simulated demographics (audit only)")
    tokens = set().union(*(set(frame["sender_token"]) for frame in samples.values()))
    demo_parts = []
    for chunk in pd.read_csv(settings.POOLED_DIR / "simulated_demographics.csv.gz", chunksize=1_000_000,
                             dtype={"sender_token": str}):
        demo_parts.append(chunk.loc[chunk["sender_token"].isin(tokens)])
    demographics = pd.concat(demo_parts, ignore_index=True).drop_duplicates(["sender_token", "source"])
    test_start = {source: manifest["splits_by_source"][source]["test"]["first_step"] for source in SOURCES}
    for name in SPLITS:
        frame = samples[name].merge(demographics, on=["sender_token", "source"], how="left", validate="many_to_one")
        for column in SIM_DEMOGRAPHIC_COLUMNS:
            frame[column] = frame[column].fillna("unknown")
        for column, (a, b) in INTERSECTIONS.items():
            frame[column] = frame[a] + "|" + frame[b]
        # An account whose first transaction falls inside the test period was never seen before it.
        frame["sender_unseen_before_test"] = frame["first_step"] >= frame["source"].map(test_start)
        frame = engineer_features(frame)
        frame["is_fraud"] = frame["is_fraud"].astype(int)
        if frame["is_fraud"].nunique() != 2:
            raise DatasetValidationError(f"The {name} sample must contain both classes.")
        samples[name] = frame
    info = {
        name: {
            "available_rows": totals[name]["rows"], "available_fraud": totals[name]["fraud"],
            "sampled_rows": int(len(samples[name])), "sampled_fraud": int(samples[name]["is_fraud"].sum()),
            "sampling": ("all fraud rows + uniform legitimate sample" if name == "train" else "uniform sample (natural fraud rate)"),
            "sampling_rate": round(rates[name], 6),
            "by_source": {
                source: {"rows": int((samples[name]["source"] == source).sum()),
                         "fraud": int(samples[name].loc[samples[name]["source"] == source, "is_fraud"].sum())}
                for source in SOURCES
            },
        } for name in SPLITS
    }
    return samples, info


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def _r(value, digits=6):
    return None if value is None or not np.isfinite(value) else round(float(value), digits)


def ranking_metrics(y, score) -> dict:
    y = np.asarray(y, dtype=int)
    if len(np.unique(y)) < 2:
        return {"average_precision": None, "roc_auc": None, "rows": int(len(y)), "fraud": int(y.sum())}
    return {"average_precision": _r(average_precision_score(y, score)), "roc_auc": _r(roc_auc_score(y, score)),
            "rows": int(len(y)), "fraud": int(y.sum())}


def score_report(frame: pd.DataFrame, score: np.ndarray) -> dict:
    report = {"overall": ranking_metrics(frame["is_fraud"], score), "by_source": {}}
    for source in SOURCES:
        mask = (frame["source"] == source).to_numpy()
        report["by_source"][source] = ranking_metrics(frame["is_fraud"].to_numpy()[mask], score[mask])
    per_source = [v["average_precision"] for v in report["by_source"].values() if v["average_precision"] is not None]
    report["macro_average_precision"] = _r(np.mean(per_source)) if per_source else None
    return report


def decision_metrics(y, probability, threshold) -> dict:
    y = np.asarray(y, dtype=int)
    probability = np.asarray(probability, dtype=float)
    predicted = (probability >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, predicted, labels=[0, 1]).ravel()
    both = len(np.unique(y)) > 1
    return {
        "threshold": _r(threshold),
        "rows": int(len(y)), "fraud": int(y.sum()),
        "average_precision": _r(average_precision_score(y, probability)) if both else None,
        "roc_auc": _r(roc_auc_score(y, probability)) if both else None,
        "brier_score": _r(brier_score_loss(y, probability)),
        "accuracy": _r(accuracy_score(y, predicted)),
        "precision": _r(precision_score(y, predicted, zero_division=0)),
        "recall": _r(recall_score(y, predicted, zero_division=0)) if y.sum() else None,
        "f1_score": _r(f1_score(y, predicted, zero_division=0)),
        "false_positive_rate": _r(fp / (fp + tn)) if (fp + tn) else None,
        "alerts_per_10k_transactions": _r(10_000 * (tp + fp) / len(y), 2) if len(y) else None,
        "false_alerts_per_10k_transactions": _r(10_000 * fp / len(y), 2) if len(y) else None,
        "confusion_matrix": {"true_negative": int(tn), "false_positive": int(fp),
                             "false_negative": int(fn), "true_positive": int(tp)},
    }


def label_metrics(y, predicted) -> dict:
    """Same decision metrics for hard labels (e.g. randomised ThresholdOptimizer output)."""
    return {k: v for k, v in decision_metrics(y, np.asarray(predicted, dtype=float), 0.5).items()
            if k not in ("threshold", "average_precision", "roc_auc", "brier_score")}


def best_f1_threshold(y, probability) -> float:
    precision, recall, thresholds = precision_recall_curve(y, probability)
    if not len(thresholds):
        return 0.5
    f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
    return float(thresholds[int(np.nanargmax(f1))])


def calibration_report(y, probability, bins: int = 10) -> dict:
    y = np.asarray(y, dtype=int)
    probability = np.asarray(probability, dtype=float)
    edges = np.linspace(0, 1, bins + 1)
    index = np.clip(np.digitize(probability, edges[1:-1]), 0, bins - 1)
    rows, ece = [], 0.0
    for b in range(bins):
        mask = index == b
        if not mask.any():
            continue
        mean_p, observed = float(probability[mask].mean()), float(y[mask].mean())
        ece += mask.mean() * abs(mean_p - observed)
        rows.append({"bin": f"{edges[b]:.1f}-{edges[b + 1]:.1f}", "rows": int(mask.sum()),
                     "mean_predicted": _r(mean_p), "observed_fraud_rate": _r(observed)})
    return {"brier_score": _r(brier_score_loss(y, probability)), "expected_calibration_error": _r(ece),
            "reliability_bins": rows,
            "note": "Isotonic calibration fitted on the validation split; measured here on the untouched test split."}


def evaluate_decision_model(dm: DecisionModel, frame: pd.DataFrame) -> dict:
    probability = dm.probability(frame)
    y = frame["is_fraud"].to_numpy()
    report = {"overall": decision_metrics(y, probability, dm.threshold), "by_source": {}, "subsets": {}}
    for source in SOURCES:
        mask = (frame["source"] == source).to_numpy()
        report["by_source"][source] = decision_metrics(y[mask], probability[mask], dm.threshold)
    unseen = frame["sender_unseen_before_test"].to_numpy(dtype=bool)
    report["subsets"]["unseen_senders"] = {
        "definition": "Test rows whose sender account first appears in the test period (never seen in train/validation/threshold).",
        "overall": decision_metrics(y[unseen], probability[unseen], dm.threshold),
        "by_source": {
            source: decision_metrics(y[unseen & m], probability[unseen & m], dm.threshold)
            for source in SOURCES if (unseen & (m := (frame["source"] == source).to_numpy())).any()
        },
    }
    report["subsets"]["seen_senders"] = decision_metrics(y[~unseen], probability[~unseen], dm.threshold)
    report["calibration"] = calibration_report(y, probability)
    report["threshold_sensitivity"] = [
        {"threshold": t, **{k: v for k, v in decision_metrics(y, probability, t).items()
                            if k in ("precision", "recall", "f1_score", "false_positive_rate",
                                     "alerts_per_10k_transactions", "false_alerts_per_10k_transactions")}}
        for t in sorted(set(SENSITIVITY_THRESHOLDS) | {round(dm.threshold, 4)})
    ]
    return report


def block_bootstrap(frame: pd.DataFrame, probability: np.ndarray, threshold: float, attributes: list[str]) -> dict:
    """Percentile intervals resampling whole (source, step) blocks of the test split."""
    replicates = settings.BOOTSTRAP_REPLICATES
    blocks = (frame["source"] + ":" + frame["step"].astype(str)).to_numpy()
    unique_blocks, block_index = np.unique(blocks, return_inverse=True)
    if len(unique_blocks) < 20 or replicates < 20:
        return {"status": "not_computed", "reason": "Too few time blocks or replicates."}
    members = [np.flatnonzero(block_index == b) for b in range(len(unique_blocks))]
    rng = np.random.default_rng(settings.RANDOM_STATE)
    y_all = frame["is_fraud"].to_numpy()
    predicted_all = (probability >= threshold).astype(int)
    metric_names = ("average_precision", "precision", "recall", "f1_score", "false_positive_rate")
    collected = {name: [] for name in metric_names}
    gaps = {a: {"false_positive_rate_difference": [], "true_positive_rate_difference": [],
                "selection_rate_difference": []} for a in attributes}
    groups = {a: frame[a].astype(str) for a in attributes}
    for _ in range(replicates):
        chosen = rng.integers(0, len(unique_blocks), len(unique_blocks))
        idx = np.concatenate([members[b] for b in chosen])
        y, p = y_all[idx], probability[idx]
        if len(np.unique(y)) < 2:
            continue
        scored = decision_metrics(y, p, threshold)
        for name in metric_names:
            collected[name].append(scored[name])
        for a in attributes:
            report = evaluate_attribute(y, predicted_all[idx], groups[a].iloc[idx].reset_index(drop=True))
            for key in gaps[a]:
                gaps[a][key].append(report[key])

    def interval(values):
        valid = [float(v) for v in values if v is not None and np.isfinite(v)]
        return {"lower_95": _r(np.percentile(valid, 2.5)), "upper_95": _r(np.percentile(valid, 97.5)),
                "valid_replicates": len(valid)} if valid else None

    return {
        "status": "available", "replicates": replicates, "blocks": int(len(unique_blocks)),
        "method": "Percentile bootstrap over whole (source, step) blocks of the test split.",
        "metrics": {name: interval(values) for name, values in collected.items()},
        "group_gaps": {a: {k: interval(v) for k, v in m.items()} for a, m in gaps.items()},
        "limitations": "Blocks preserve within-step dependence but not repeated-account dependence across steps. "
                       "Many attributes are compared, so intervals are descriptive; no multiplicity correction is applied.",
    }


# --------------------------------------------------------------------------
# Model selection and final fitting
# --------------------------------------------------------------------------
def compare_candidates(feature_set_name: str, train: pd.DataFrame, validation: pd.DataFrame) -> tuple[dict, dict]:
    feature_set = FEATURE_SETS[feature_set_name]
    X, y = train[feature_set.columns], train["is_fraud"].to_numpy()
    pos_weight = float((y == 0).sum() / max(1, (y == 1).sum()))
    fitted, results = {}, {}
    for name, estimator in candidate_estimators(pos_weight).items():
        log(f"  {feature_set_name}: fitting {name}")
        started = time.perf_counter()
        fitted[name] = fit_candidate(name, estimator, feature_set, X, y)
        seconds = time.perf_counter() - started
        score = fitted[name].predict_proba(validation[feature_set.columns])[:, 1]
        results[name] = {**score_report(validation, score), "fit_seconds": round(seconds, 1)}
    fitted["soft_voting_ensemble"] = SoftVotingEnsemble({k: fitted[k] for k in ENSEMBLE_MEMBERS})
    score = fitted["soft_voting_ensemble"].predict_proba(validation[feature_set.columns])[:, 1]
    results["soft_voting_ensemble"] = {**score_report(validation, score), "fit_seconds": None,
                                       "members": list(ENSEMBLE_MEMBERS)}
    return fitted, results


def refit_weighted(model_name: str, feature_set_name: str, train: pd.DataFrame, weights: np.ndarray):
    feature_set = FEATURE_SETS[feature_set_name]
    X, y = train[feature_set.columns], train["is_fraud"].to_numpy()
    estimators = candidate_estimators(float((y == 0).sum() / max(1, (y == 1).sum())))
    if model_name == "soft_voting_ensemble":
        return SoftVotingEnsemble({k: fit_candidate(k, estimators[k], feature_set, X, y, weights) for k in ENSEMBLE_MEMBERS})
    return fit_candidate(model_name, estimators[model_name], feature_set, X, y, weights)


def finalize(name: str, model, feature_set_name: str, validation: pd.DataFrame, threshold_split: pd.DataFrame,
             mitigation: str = "none") -> DecisionModel:
    dm = DecisionModel(name=name, feature_set=feature_set_name, model=model, mitigation=mitigation)
    dm.calibrator = fit_isotonic(dm.raw_score(validation), validation["is_fraud"].to_numpy())
    dm.threshold = best_f1_threshold(threshold_split["is_fraud"].to_numpy(), dm.probability(threshold_split))
    dm.metadata = {
        "calibration": "isotonic regression fitted on the validation split",
        "threshold_policy": "F1-maximising threshold on calibrated scores of the threshold split; lowest threshold on ties; "
                            "model not refitted afterwards",
    }
    return dm


class _DecisionEstimator:
    """Expose a DecisionModel's calibrated probability to Fairlearn."""

    def __init__(self, dm: DecisionModel):
        self.dm = dm
        self.classes_ = np.array([0, 1])

    def fit(self, X, y):
        return self

    def predict_proba(self, X):
        p = self.dm.probability(X)
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return self.dm.decide(X)


def threshold_optimizer(dm: DecisionModel, threshold_split: pd.DataFrame, test: pd.DataFrame, attribute: str):
    from fairlearn.postprocessing import ThresholdOptimizer

    wrapped = Float64ProbabilityEstimator(_DecisionEstimator(dm))
    optimizer = ThresholdOptimizer(estimator=wrapped, constraints="false_positive_rate_parity",
                                   objective="balanced_accuracy_score", prefit=True, predict_method="predict_proba")
    optimizer.fit(threshold_split[dm.columns], threshold_split["is_fraud"].to_numpy(),
                  sensitive_features=threshold_split[attribute].astype(str).to_numpy())
    return optimizer.predict(test[dm.columns], sensitive_features=test[attribute].astype(str).to_numpy(),
                             random_state=settings.RANDOM_STATE)


def mitigation_experiments(baseline: DecisionModel, samples: dict) -> tuple[dict, DecisionModel | None]:
    train, validation, threshold_split, test = (samples[n] for n in SPLITS)
    y_test = test["is_fraud"].to_numpy()
    baseline_predictions = baseline.decide(test)
    attributes = list(dict.fromkeys([*settings.MITIGATION_ATTRIBUTES, settings.SERVED_MITIGATION_ATTRIBUTE]))
    results, served = {}, None
    for attribute in attributes:
        if attribute not in train or train[attribute].nunique() < 2:
            continue
        log(f"  mitigation: {attribute}")
        groups_test = test[attribute].astype(str).reset_index(drop=True)
        entry = {"attribute_type": "simulated_demographic" if attribute.startswith("sim") else "operational"}
        base = evaluate_attribute(y_test, baseline_predictions, groups_test)
        base["performance"] = label_metrics(y_test, baseline_predictions)
        entry["baseline"] = base

        weights = reweighing_weights(train["is_fraud"].to_numpy(), train[attribute])
        weighted_model = refit_weighted(baseline.name, baseline.feature_set, train, weights)
        weighted = finalize(baseline.name, weighted_model, baseline.feature_set, validation, threshold_split,
                            mitigation=f"reweighing:{attribute}")
        predictions = weighted.decide(test)
        reweighed = evaluate_attribute(y_test, predictions, groups_test)
        reweighed["performance"] = label_metrics(y_test, predictions)
        reweighed["threshold"] = _r(weighted.threshold)
        reweighed["weights"] = {
            "formula": "w(g,y) = P(g)P(y)/P(g,y) on the train sample, normalised to mean 1; no clipping",
            "min": _r(weights.min()), "max": _r(weights.max()),
        }
        entry["reweighing"] = reweighed
        if attribute == settings.SERVED_MITIGATION_ATTRIBUTE:
            served = weighted
        label_counts = threshold_split.groupby(threshold_split[attribute].astype(str))["is_fraud"].agg(["min", "max"])
        single_label = sorted(label_counts.index[label_counts["min"] == label_counts["max"]])
        try:
            if single_label:
                raise ValueError("not applicable: group(s) " + ", ".join(single_label) + " contain only one class in the "
                                 "threshold split (no fraud), so group-specific FPR/TPR thresholds cannot be estimated")
            adjusted = threshold_optimizer(baseline, threshold_split, test, attribute)
            optimized = evaluate_attribute(y_test, adjusted, groups_test)
            optimized["performance"] = label_metrics(y_test, adjusted)
            optimized["status"] = "available"
            optimized["settings"] = ("Fairlearn ThresholdOptimizer, constraints=false_positive_rate_parity, "
                                     "objective=balanced_accuracy_score, fitted on the threshold split, randomised "
                                     f"predictions with random_state={settings.RANDOM_STATE}; needs the group value "
                                     "at prediction time, so it is offline only")
        except Exception as exc:
            optimized = {"status": "unavailable", "reason": str(exc)[:300]}
        entry["threshold_optimizer"] = optimized
        entry["note"] = ("All three decisions are evaluated on the same test rows. Reweighing changes only training "
                         "weights; ThresholdOptimizer uses group-specific randomised thresholds.")
        results[attribute] = entry
    return results, served


# --------------------------------------------------------------------------
# Explanation evaluation (computational; no human participants)
# --------------------------------------------------------------------------
def explanation_evaluation(explainer: ModelExplainer, dm: DecisionModel, sample: pd.DataFrame,
                           reference: pd.DataFrame) -> dict:
    rng = np.random.default_rng(settings.RANDOM_STATE)
    columns = dm.columns
    values, expected = explainer.explain(sample)
    raw = dm.raw_score(sample)
    additivity = np.abs(expected + values.sum(axis=1) - raw)

    numeric = [c for c in columns if c in FEATURE_SETS[dm.feature_set].numeric]
    stability_rows = sample.head(100)
    base_values, _ = explainer.explain(stability_rows)
    spearman, top3 = [], []
    for _ in range(5):
        perturbed = stability_rows.copy()
        noise = rng.normal(0, 0.01, size=(len(perturbed), len(numeric)))
        perturbed[numeric] = perturbed[numeric].to_numpy(dtype=float) * (1 + noise)
        new_values, _ = explainer.explain(perturbed)
        for a, b in zip(base_values, new_values):
            ra, rb = pd.Series(np.abs(a)).rank(), pd.Series(np.abs(b)).rank()
            spearman.append(float(ra.corr(rb)))
            ta, tb = set(np.argsort(-np.abs(a))[:3]), set(np.argsort(-np.abs(b))[:3])
            top3.append(len(ta & tb) / len(ta | tb))

    fill = {c: (reference[c].median() if c in numeric else reference[c].mode().iloc[0]) for c in columns}
    order = np.argsort(-raw)[:200]
    deletion = {}
    for k in (1, 3):
        drop_top, drop_random = [], []
        for i in order:
            row = sample.iloc[[i]]
            top = [columns[j] for j in np.argsort(-values[i])[:k]]
            replaced = row.copy()
            for c in top:
                replaced[c] = fill[c]
            drop_top.append(raw[i] - dm.raw_score(replaced)[0])
            random_drops = []
            for _ in range(3):
                pick = rng.choice(columns, size=k, replace=False)
                replaced = row.copy()
                for c in pick:
                    replaced[c] = fill[c]
                random_drops.append(raw[i] - dm.raw_score(replaced)[0])
            drop_random.append(float(np.mean(random_drops)))
        deletion[f"top_{k}"] = {"mean_score_drop_shap_ranked": _r(np.mean(drop_top)),
                                "mean_score_drop_random": _r(np.mean(drop_random))}
    return {
        "status": "computed",
        "sample": f"{len(sample)} test rows, stratified 50% fraud / 50% legitimate",
        "methods": explainer.methods,
        "background_rows": explainer.background_rows,
        "additivity": {"max_abs_error": _r(additivity.max(), 8), "mean_abs_error": _r(additivity.mean(), 8),
                       "check": "expected value + sum(SHAP) vs uncalibrated model score"},
        "stability": {"rows": int(len(stability_rows)), "perturbations_per_row": 5,
                      "perturbation": "numeric inputs multiplied by (1 + N(0, 0.01))",
                      "mean_spearman_rank_correlation": _r(np.nanmean(spearman)),
                      "mean_top3_jaccard": _r(np.mean(top3))},
        "deletion": {"rows": int(len(order)), "replacement": "train-sample median (numeric) / mode (categorical)",
                     **deletion,
                     "reading": "A larger drop for SHAP-ranked than random features indicates the attributions "
                                "identify features the model actually relies on (faithfulness)."},
        "human_evaluation": "Not conducted. No participant data exist; usefulness and clarity for staff are untested.",
    }


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------
def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return _json_safe(value.tolist())
    if isinstance(value, np.generic):
        return _json_safe(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(_json_safe(value), indent=2, allow_nan=False), encoding="utf-8")


def _software_versions() -> dict:
    from importlib.metadata import PackageNotFoundError, version
    import platform

    result = {"python": platform.python_version()}
    for package in ("numpy", "pandas", "scikit-learn", "xgboost", "lightgbm", "shap", "fairlearn", "scipy"):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            result[package] = None
    return result


def train_pooled() -> dict:
    import joblib

    started = time.perf_counter()
    manifest = load_manifest()
    samples, sample_info = load_samples(manifest)
    train, validation, threshold_split, test = (samples[n] for n in SPLITS)

    tasks, comparison = {}, {}
    for feature_set_name in FEATURE_SETS:
        log(f"Comparing candidates for {feature_set_name}")
        fitted, results = compare_candidates(feature_set_name, train, validation)
        selected = max(results, key=lambda n: results[n]["macro_average_precision"] or -1)
        comparison[feature_set_name] = {"candidates": results, "selected": selected,
                                        "selection_rule": "highest macro-average (per-source) PR-AUC on the validation split"}
        tasks[feature_set_name] = finalize(selected, fitted[selected], feature_set_name, validation, threshold_split)

    baseline = tasks["post_transaction"]
    log("Evaluating on the untouched test split")
    evaluation = {name: evaluate_decision_model(dm, test) for name, dm in tasks.items()}
    baseline_probability = baseline.probability(test)
    baseline_predictions = (baseline_probability >= baseline.threshold).astype(int)

    audit_attributes = [a for a in OPERATIONAL_GROUPS] + list(SIM_DEMOGRAPHIC_COLUMNS) + list(INTERSECTIONS)
    fairness = evaluate_fairness(test["is_fraud"].to_numpy(), baseline_predictions, test.reset_index(drop=True),
                                 audit_attributes)
    fairness["by_attribute_pre_authorisation"] = evaluate_fairness(
        test["is_fraud"].to_numpy(), tasks["pre_authorisation"].decide(test), test.reset_index(drop=True),
        audit_attributes)["by_attribute"]
    log("Offline mitigation experiments")
    fairness["offline_mitigation"], reweighted = mitigation_experiments(baseline, samples)

    log("Bootstrap intervals")
    intervals = block_bootstrap(test.reset_index(drop=True), baseline_probability, baseline.threshold,
                                ["txn_type", "amount_band", "simA_residence", "simB_residence", "simB_income_band", "simB_sex"])

    log("SHAP explanations and computational explanation checks")
    background = validation.sample(settings.SHAP_BACKGROUND_ROWS, random_state=settings.RANDOM_STATE)
    explainer = ModelExplainer(baseline, background)
    half = settings.MAX_SHAP_ROWS // 2
    shap_sample = pd.concat([
        test[test["is_fraud"] == 1].sample(min(half, int(test["is_fraud"].sum())), random_state=settings.RANDOM_STATE),
        test[test["is_fraud"] == 0].sample(half, random_state=settings.RANDOM_STATE),
    ]).reset_index(drop=True)
    shap_report = global_importance(explainer, shap_sample)
    explanation_eval = explanation_evaluation(explainer, baseline, shap_sample, train)
    pre_auth_explainer = ModelExplainer(tasks["pre_authorisation"], background)
    shap_report_pre_auth = global_importance(pre_auth_explainer, shap_sample)

    version = settings.next_version(POOLED_SCHEMA.name)
    output = settings.version_dir(POOLED_SCHEMA.name, version)
    variants = {"baseline": baseline}
    if reweighted is not None:
        variants["reweighted"] = reweighted
    bundle = {"variants": variants, "pre_authorisation": tasks["pre_authorisation"], "background": background,
              "default_variant": "baseline", "version": version}
    joblib.dump(bundle, output / "saved_model.pkl", compress=3)

    metrics = evaluation["post_transaction"]["overall"]
    served_eval = {"baseline": metrics}
    if reweighted is not None:
        served_eval["reweighted"] = evaluate_decision_model(reweighted, test)["overall"]
    metadata = {
        "schema_name": POOLED_SCHEMA.name, "version": version,
        "model_name": baseline.name, "threshold": baseline.threshold,
        "feature_set": baseline.feature_set, "feature_columns": baseline.columns,
        "variants": {
            name: {"model_name": dm.name, "mitigation": dm.mitigation, "threshold": dm.threshold,
                   "feature_set": dm.feature_set}
            for name, dm in variants.items()
        },
        "default_variant": "baseline",
        "decision_policy": "Default live decisions use the unmitigated baseline. The reweighted variant can be selected "
                           f"per request; it was trained with Kamiran-Calders weights on {settings.SERVED_MITIGATION_ATTRIBUTE} "
                           "(a SIMULATED attribute) and needs no group input at prediction time.",
        **baseline.metadata,
        "demographic_inputs": [],
    }
    write_json(output / "model_metadata.json", metadata)
    write_json(output / "metrics.json", metrics)
    write_json(output / "fairness_report.json", fairness)
    write_json(output / "shap_report.json", {"post_transaction": shap_report, "pre_authorisation": shap_report_pre_auth})
    write_json(output / "explanation_evaluation.json", explanation_eval)

    src = manifest["sources"]
    summary = {
        "validation_protocol": "pooled-chronological-4way-v1",
        "schema_name": POOLED_SCHEMA.name, "schema_display_name": POOLED_SCHEMA.display_name,
        "version": version, "trained_at": datetime.now(timezone.utc).isoformat(),
        "training_seconds": round(time.perf_counter() - started, 1),
        "dataset_sources": [src[s]["file"] for s in SOURCES],
        "dataset_source_hash": {s: src[s]["sha256"] for s in SOURCES},
        "dataset_rows_total": sum(src[s]["row_accounting"]["source_rows"] for s in SOURCES),
        "dataset_rows_valid": sum(src[s]["row_accounting"]["retained_rows"] for s in SOURCES),
        "dataset_rows_used": sum(v["sampled_rows"] for v in sample_info.values()),
        "sampled": True,
        "prepared_data_quality": {
            "invalid_time_rows": sum(src[s]["row_accounting"]["invalid_rows_removed"] for s in SOURCES),
            "invalid_label_rows": sum(src[s]["row_accounting"]["invalid_label_rows"] for s in SOURCES),
            "exact_duplicate_rows_retained": sum(src[s]["row_accounting"]["exact_duplicate_rows_retained"] for s in SOURCES),
        },
        "split": {
            "policy": "Chronological within source: train / validation / threshold / test; test untouched until final evaluation.",
            "partitions": {
                name: {"available_rows": info["available_rows"], "sampled_rows": info["sampled_rows"],
                       "fraud_rows": info["sampled_fraud"], "legitimate_rows": info["sampled_rows"] - info["sampled_fraud"],
                       "time_min": int(samples[name]["step"].min()), "time_max": int(samples[name]["step"].max()),
                       "by_source": info["by_source"], "sampling": info["sampling"]}
                for name, info in sample_info.items()
            },
            "roles": manifest["split_policy"]["roles"],
        },
        "selected_model": baseline.name,
        "hyperparameters": HYPERPARAMETER_NOTE,
        "model_comparison": comparison,
        "feature_sets": {name: {"description": fs.description, "columns": fs.columns} for name, fs in FEATURE_SETS.items()},
        "feature_ablation": {
            "post_transaction": evaluation["post_transaction"]["overall"],
            "pre_authorisation": evaluation["pre_authorisation"]["overall"],
            "note": "Pre-authorisation model selected independently among the same candidates on the same rows and splits.",
        },
        "metrics": metrics,
        "evaluation": evaluation,
        "served_variants_test": served_eval,
        "fairness_report": fairness,
        "uncertainty_intervals": intervals,
        "shap_report": shap_report,
        "shap_report_pre_authorisation": shap_report_pre_auth,
        "explanation_evaluation": explanation_eval,
        "account_overlap": {
            "test_rows_with_sender_seen_before": int((~test["sender_unseen_before_test"]).sum()),
            "test_row_share_with_sender_seen_before": _r((~test["sender_unseen_before_test"]).mean()),
            "by_source": {s: manifest["sources"][s]["accounts"] for s in SOURCES},
        },
        "dataset_stats": {
            "total_transactions": sum(v["sampled_rows"] for v in sample_info.values()),
            "fraud_count": sum(v["sampled_fraud"] for v in sample_info.values()),
            "legitimate_count": sum(v["sampled_rows"] - v["sampled_fraud"] for v in sample_info.values()),
        },
        "model_metadata": metadata,
        "software_versions": _software_versions(),
        "dataset_manifest_git": manifest.get("git"),
        "research_limitations": [
            "Both sources are synthetic simulators; results do not establish performance for Sierra Leonean operators or customers.",
            "Demographic attributes are SIMULATED (scenario A independent, scenario B behaviour-linked by assumption); they are not real people's data.",
            "The two simulators have very different fraud rates and fraud patterns; pooled figures are always shown with per-source figures.",
            "The primary model uses post-transaction balances, so it supports post-event review, not pre-authorisation blocking.",
            "The F1-selected threshold is a research choice, not an operator-approved cost or workload policy.",
            "SHAP values describe contributions to the model score, not causes or proof of fraud; staff usefulness is untested.",
            "Calibrated probabilities are calibrated to these simulated base rates only.",
            "Bootstrap intervals resample time blocks, not account clusters; many comparisons are reported without correction.",
        ],
    }
    write_json(output / "training_summary.json", summary)
    settings.set_current_version(POOLED_SCHEMA.name, version)
    settings.set_active_schema_name(POOLED_SCHEMA.name)
    log(f"Done: version {version} in {summary['training_seconds']} s")
    return summary
