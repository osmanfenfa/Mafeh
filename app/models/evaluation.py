"""Metrics, uncertainty estimates, fairness experiments and explanation evaluation."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, confusion_matrix, f1_score,
    precision_recall_curve, precision_score, recall_score, roc_auc_score,
)

from app.config import settings
from app.explain import ModelExplainer
from app.fairness import Float64ProbabilityEstimator, evaluate_attribute, reweighing_weights
from app.modeling import DecisionModel, SoftVotingEnsemble, candidate_estimators, fit_candidate, fit_isotonic
from app.models.training_data import log
from app.utils import FEATURE_SETS, SOURCES, SPLITS

SENSITIVITY_THRESHOLDS = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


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
    report["by_source_txn_type"] = txn_type_ranking(frame, probability)
    report["calibration"] = calibration_report(y, probability)
    report["threshold_sensitivity"] = [
        {"threshold": t, **{k: v for k, v in decision_metrics(y, probability, t).items()
                            if k in ("precision", "recall", "f1_score", "false_positive_rate",
                                     "alerts_per_10k_transactions", "false_alerts_per_10k_transactions")}}
        for t in sorted(set(SENSITIVITY_THRESHOLDS) | {round(dm.threshold, 4)})
    ]
    return report


def txn_type_ranking(frame: pd.DataFrame, score: np.ndarray) -> dict:
    """PR-AUC against the base rate inside each (source, transaction type) that contains fraud.

    PR-AUC of a random ranking equals the fraud prevalence, so lift = PR-AUC / prevalence shows how much
    signal the model finds beyond simply knowing the transaction type.
    """
    y = frame["is_fraud"].to_numpy()
    result = {}
    for (source, txn_type), index in frame.groupby(["source", "txn_type"]).indices.items():
        if y[index].sum() == 0:
            continue
        metrics = ranking_metrics(y[index], score[index])
        prevalence = float(y[index].mean())
        metrics["prevalence"] = _r(prevalence)
        metrics["lift_over_random"] = _r(metrics["average_precision"] / prevalence) if metrics["average_precision"] else None
        result[f"{source}:{txn_type}"] = metrics
    return result


def _time_blocks(frame: pd.DataFrame) -> list[np.ndarray]:
    blocks = (frame["source"] + ":" + frame["step"].astype(str)).to_numpy()
    unique_blocks, block_index = np.unique(blocks, return_inverse=True)
    order = np.argsort(block_index, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(block_index[order])) + 1)


def fast_average_precision(y: np.ndarray, score: np.ndarray) -> float | None:
    """Same step-wise definition as sklearn's average_precision_score, without its input checks."""
    positives = y.sum()
    if positives == 0 or positives == len(y):
        return None
    order = np.argsort(-score, kind="mergesort")
    y, score = y[order], score[order]
    distinct = np.r_[np.flatnonzero(np.diff(score)), len(score) - 1]
    tps = np.cumsum(y)[distinct]
    precision = tps / (distinct + 1)
    recall = tps / positives
    return float(np.sum(np.diff(np.r_[0.0, recall]) * precision))


def paired_model_bootstrap(frame: pd.DataFrame, scores: dict[str, np.ndarray], reference: str) -> dict:
    """Paired percentile intervals for macro PR-AUC(candidate) - macro PR-AUC(reference) on the test split.

    Every model is scored on the same resampled (source, step) blocks in each replicate. Reporting only:
    the test split was not used to choose anything.
    """
    replicates = settings.BOOTSTRAP_REPLICATES
    members = _time_blocks(frame)
    if len(members) < 20 or replicates < 20:
        return {"status": "not_computed", "reason": "Too few time blocks or replicates."}
    y_all = frame["is_fraud"].to_numpy()
    source_all = frame["source"].to_numpy()

    def macro(idx):
        y, src = y_all[idx], source_all[idx]
        values = {name: [] for name in scores}
        for source in SOURCES:
            mask = src == source
            for name, score in scores.items():
                values[name].append(fast_average_precision(y[mask], score[idx][mask]))
        return {name: np.mean([v for v in vs if v is not None]) if any(v is not None for v in vs) else np.nan
                for name, vs in values.items()}

    observed = macro(np.arange(len(frame)))
    rng = np.random.default_rng(settings.RANDOM_STATE)
    differences = {name: [] for name in scores if name != reference}
    for _ in range(replicates):
        chosen = rng.integers(0, len(members), len(members))
        values = macro(np.concatenate([members[b] for b in chosen]))
        for name in differences:
            differences[name].append(values[name] - values[reference])
    result = {}
    for name, diffs in differences.items():
        diffs = np.asarray([d for d in diffs if np.isfinite(d)])
        lower, upper = (np.percentile(diffs, [2.5, 97.5]) if len(diffs) else (np.nan, np.nan))
        result[name] = {
            "observed_macro_pr_auc": _r(observed[name]),
            "observed_difference_vs_reference": _r(observed[name] - observed[reference]),
            "difference_lower_95": _r(lower), "difference_upper_95": _r(upper),
            "share_of_replicates_better_than_reference": _r(float(np.mean(diffs > 0))) if len(diffs) else None,
            "interval_excludes_zero": bool(lower > 0 or upper < 0) if len(diffs) else None,
        }
    return {
        "status": "available", "reference": reference, "reference_macro_pr_auc": _r(observed[reference]),
        "replicates": replicates, "blocks": len(members),
        "method": "Paired percentile bootstrap over whole (source, step) blocks of the test split; macro PR-AUC = "
                  "mean of per-source PR-AUC. Reporting only - selection used the validation split.",
        "comparisons": result,
    }


def block_bootstrap(frame: pd.DataFrame, probability: np.ndarray, threshold: float, attributes: list[str]) -> dict:
    """Percentile intervals resampling whole (source, step) blocks of the test split."""
    replicates = settings.BOOTSTRAP_REPLICATES
    members = _time_blocks(frame)
    if len(members) < 20 or replicates < 20:
        return {"status": "not_computed", "reason": "Too few time blocks or replicates."}
    rng = np.random.default_rng(settings.RANDOM_STATE)
    y_all = frame["is_fraud"].to_numpy()
    predicted_all = (probability >= threshold).astype(int)
    metric_names = ("average_precision", "precision", "recall", "f1_score", "false_positive_rate")
    collected = {name: [] for name in metric_names}
    gaps = {a: {"false_positive_rate_difference": [], "true_positive_rate_difference": [],
                "selection_rate_difference": []} for a in attributes}
    groups = {a: frame[a].astype(str) for a in attributes}
    for _ in range(replicates):
        chosen = rng.integers(0, len(members), len(members))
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
        "status": "available", "replicates": replicates, "blocks": int(len(members)),
        "method": "Percentile bootstrap over whole (source, step) blocks of the test split.",
        "metrics": {name: interval(values) for name, values in collected.items()},
        "group_gaps": {a: {k: interval(v) for k, v in m.items()} for a, m in gaps.items()},
        "limitations": "Blocks preserve within-step dependence but not repeated-account dependence across steps. "
                       "Many attributes are compared, so intervals are descriptive; no multiplicity correction is applied.",
    }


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


def threshold_optimizer(dm: DecisionModel, threshold_split: pd.DataFrame, test: pd.DataFrame, attribute: str,
                        eligible: list[str]) -> np.ndarray:
    """Group-specific randomised thresholds for the `eligible` groups; every other row keeps the baseline decision.

    Groups with no fraud in the threshold split have no defined TPR, so Fairlearn cannot place a threshold on
    their ROC curve; they keep the single baseline threshold rather than blocking the whole attribute.
    """
    from fairlearn.postprocessing import ThresholdOptimizer

    wrapped = Float64ProbabilityEstimator(_DecisionEstimator(dm))
    optimizer = ThresholdOptimizer(estimator=wrapped, constraints="false_positive_rate_parity",
                                   objective="balanced_accuracy_score", prefit=True, predict_method="predict_proba")
    fit_rows = threshold_split[attribute].astype(str).isin(eligible).to_numpy()
    optimizer.fit(threshold_split.loc[fit_rows, dm.columns], threshold_split.loc[fit_rows, "is_fraud"].to_numpy(),
                  sensitive_features=threshold_split.loc[fit_rows, attribute].astype(str).to_numpy())
    predictions = dm.decide(test).astype(int)
    rows = test[attribute].astype(str).isin(eligible).to_numpy()
    if rows.any():
        predictions[rows] = optimizer.predict(test.loc[rows, dm.columns],
                                              sensitive_features=test.loc[rows, attribute].astype(str).to_numpy(),
                                              random_state=settings.RANDOM_STATE)
    return predictions


def decision_intervals(frame: pd.DataFrame, predictions: np.ndarray, groups: pd.Series) -> dict:
    """Block-bootstrap 95% intervals for the FPR gap, FPR ratio and F1 of one set of decisions."""
    replicates = settings.BOOTSTRAP_REPLICATES
    members = _time_blocks(frame)
    if len(members) < 20 or replicates < 20:
        return {"status": "not_computed"}
    y_all, p_all = frame["is_fraud"].to_numpy(), np.asarray(predictions, dtype=int)
    codes, labels = pd.factorize(groups.astype(str).to_numpy())
    k = len(labels)
    rng = np.random.default_rng(settings.RANDOM_STATE)
    gaps, ratios, f1s = [], [], []
    for _ in range(replicates):
        idx = np.concatenate([members[b] for b in rng.integers(0, len(members), len(members))])
        y, p, c = y_all[idx], p_all[idx], codes[idx]
        negative = y == 0
        n = np.bincount(c[negative], minlength=k)
        fp = np.bincount(c[negative & (p == 1)], minlength=k)
        rates = fp[n > 0] / n[n > 0]
        if len(rates) > 1:
            gaps.append(rates.max() - rates.min())
            if rates.min() > 0:
                ratios.append(rates.max() / rates.min())
        tp = int(((p == 1) & (y == 1)).sum())
        f1s.append(2 * tp / max(1, 2 * tp + int((negative & (p == 1)).sum()) + int(((p == 0) & (y == 1)).sum())))

    def interval(values):
        return {"lower_95": _r(np.percentile(values, 2.5)), "upper_95": _r(np.percentile(values, 97.5))} if values else None

    return {"false_positive_rate_difference": interval(gaps), "false_positive_rate_ratio": interval(ratios),
            "f1_score": interval(f1s), "replicates": replicates}


def _trade_off_row(report: dict, intervals: dict) -> dict:
    performance = report["performance"]
    return {
        "false_positive_rate_difference": report["false_positive_rate_difference"],
        "false_positive_rate_difference_95": intervals.get("false_positive_rate_difference"),
        "false_positive_rate_ratio": report["false_positive_rate_ratio"],
        "f1_score": performance["f1_score"], "f1_score_95": intervals.get("f1_score"),
        "precision": performance["precision"], "recall": performance["recall"],
        "false_positive_rate": performance["false_positive_rate"],
        "alerts_per_10k_transactions": performance["alerts_per_10k_transactions"],
    }


def mitigation_experiments(baseline: DecisionModel, samples: dict, config: dict) -> tuple[dict, DecisionModel | None]:
    from app.models.model_selection import refit_weighted

    train, validation, threshold_split, test = (samples[n] for n in SPLITS)
    test = test.reset_index(drop=True)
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
        trade_off = {"baseline": _trade_off_row(base, decision_intervals(test, baseline_predictions, groups_test))}

        weights = reweighing_weights(train["is_fraud"].to_numpy(), train[attribute])
        weighted_model = refit_weighted(baseline.name, baseline.feature_set, train, weights, config)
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
        trade_off["reweighing"] = _trade_off_row(reweighed, decision_intervals(test, predictions, groups_test))
        if attribute == settings.SERVED_MITIGATION_ATTRIBUTE:
            served = weighted
        label_counts = threshold_split.groupby(threshold_split[attribute].astype(str))["is_fraud"].agg(["min", "max"])
        single_label = sorted(label_counts.index[label_counts["min"] == label_counts["max"]])
        eligible = sorted(set(label_counts.index) - set(single_label))
        try:
            if len(eligible) < 2:
                raise ValueError("not applicable: fewer than two groups contain both fraud and legitimate rows in the "
                                 "threshold split (fraud-free: " + ", ".join(single_label) + ")")
            adjusted = threshold_optimizer(baseline, threshold_split, test, attribute, eligible)
            optimized = evaluate_attribute(y_test, adjusted, groups_test)
            optimized["performance"] = label_metrics(y_test, adjusted)
            optimized["status"] = "available"
            optimized["groups_with_own_threshold"] = eligible
            optimized["groups_keeping_baseline_threshold"] = single_label
            optimized["settings"] = ("Fairlearn ThresholdOptimizer, constraints=false_positive_rate_parity, "
                                     "objective=balanced_accuracy_score, fitted on the threshold split rows of groups "
                                     "that contain fraud there (fraud-free groups keep the baseline threshold), "
                                     f"randomised predictions with random_state={settings.RANDOM_STATE}; needs the group "
                                     "value at prediction time, so it is offline only")
            trade_off["threshold_optimizer"] = _trade_off_row(optimized, decision_intervals(test, adjusted, groups_test))
        except Exception as exc:
            optimized = {"status": "unavailable", "reason": str(exc)[:300]}
        entry["threshold_optimizer"] = optimized
        entry["trade_off"] = trade_off
        entry["note"] = ("All three decisions are evaluated on the same test rows. Reweighing changes only training "
                         "weights; ThresholdOptimizer uses group-specific randomised thresholds.")
        results[attribute] = entry
    return results, served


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
