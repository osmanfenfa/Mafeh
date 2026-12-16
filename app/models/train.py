"""Compatibility exports for the pooled training pipeline.

The implementation is split into focused modules; this module keeps the
historical import path stable for the CLI, tests and existing tooling.
"""
from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from app.config import settings
from app.explain import ModelExplainer, global_importance
from app.fairness import Float64ProbabilityEstimator, evaluate_attribute, evaluate_fairness, reweighing_weights
from app.modeling import (
    HYBRID_WEIGHTS, HYPERPARAMETER_NOTE, TUNING_SPACE, DecisionModel, SoftVotingEnsemble,
    candidate_estimators, fit_candidate, fit_isotonic, tuning_trials,
)
from app.models.evaluation import (
    SENSITIVITY_THRESHOLDS, _DecisionEstimator, _r, best_f1_threshold, block_bootstrap,
    calibration_report, decision_intervals, decision_metrics, evaluate_decision_model,
    explanation_evaluation, fast_average_precision, finalize, label_metrics, mitigation_experiments,
    paired_model_bootstrap, ranking_metrics, score_report, threshold_optimizer, txn_type_ranking,
)
from app.models.model_selection import (
    ENSEMBLE_MEMBERS, HYBRID, NOVELTY_COLUMNS, NOVELTY_ENSEMBLE, NOVELTY_GRID, NOVELTY_TYPES,
    _known_macro, _macro, _novelty_report, _novelty_scopes, _weight_grid, compare_candidates,
    hybrid_member_weights, novelty_aware_selection, refit_weighted, select_task_models,
)
from app.models.training_data import INTERSECTIONS, load_manifest, load_samples, log
from app.utils import (
    DatasetValidationError, FEATURE_SETS, HISTORY_NUMERIC, OPERATIONAL_GROUPS, POOLED_SCHEMA,
    SIM_DEMOGRAPHIC_COLUMNS, SOURCES, SPLITS, TASK_FEATURE_SETS, engineer_features,
)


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

    selection = select_task_models(train, validation, threshold_split, test)
    tasks, comparison, configs = selection["tasks"], selection["comparison"], selection["configs"]
    baseline = tasks["post_transaction"]
    config = configs["post_transaction"]

    log("Paired bootstrap of model differences (test split, reporting only)")
    test_reset = test.reset_index(drop=True)
    candidate_scores = dict(selection["test_scores"][baseline.feature_set])
    other_sets = [fs for fs in TASK_FEATURE_SETS["post_transaction"] if fs != baseline.feature_set]
    for fs in other_sets:
        alternative = selection["ablation"][fs]["model"]
        candidate_scores[f"{alternative} [{fs}]"] = selection["test_scores"][fs][alternative]
    model_differences = paired_model_bootstrap(test_reset, candidate_scores, baseline.name)
    model_differences["feature_set_of_reference"] = baseline.feature_set
    del selection["test_scores"]

    novelty = selection["novelty_selection"]
    del selection["fitted"]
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
    fairness["offline_mitigation"], reweighted = mitigation_experiments(baseline, samples, config)

    log("Bootstrap intervals")
    intervals = block_bootstrap(test.reset_index(drop=True), baseline_probability, baseline.threshold,
                                ["txn_type", "source", "amount_band", "simA_residence", "simB_residence", "simC_residence",
                                 "simC_income_band", "simC_sex"])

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
        "history_inputs_used": [c for c in HISTORY_NUMERIC if c in baseline.columns],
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
            **selection["ablation"],
            "note": "Test-split ranking metrics (uncalibrated scores) of the best validation candidate in each feature set; "
                    "same rows and splits. History sets add account history from earlier steps "
                    f"({', '.join(HISTORY_NUMERIC)}). Reporting only.",
        },
        "tuned_configuration": config,
        "model_difference_bootstrap": model_differences,
        "novelty_experiment": novelty,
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
