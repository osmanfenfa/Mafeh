"""Candidate fitting, comparison, novelty search and model selection."""
from __future__ import annotations

import time

import numpy as np
import pandas as pd

from app.config import settings
from app.modeling import (
    HYBRID_WEIGHTS, TUNING_SPACE, DecisionModel, SoftVotingEnsemble, candidate_estimators,
    fit_candidate, tuning_trials,
)
from app.models.evaluation import _r, fast_average_precision, finalize, paired_model_bootstrap, score_report
from app.models.training_data import log
from app.utils import FEATURE_SETS, SOURCES, TASK_FEATURE_SETS

ENSEMBLE_MEMBERS = ("random_forest", "xgboost", "lightgbm")


HYBRID = "hybrid_anomaly_ensemble"


NOVELTY_TYPES = (("paysim", "CASH_OUT"), ("paysim", "TRANSFER"))


NOVELTY_ENSEMBLE = "novelty_weighted_ensemble"


NOVELTY_COLUMNS = ("random_forest", "xgboost", "lightgbm", "isolation_forest_by_type", "isolation_forest")


NOVELTY_GRID = {"step": 0.025, "random_forest_min": 0.5, "xgboost": 0.2, "lightgbm": 0.2, "isolation_forest_by_type": 0.3}


def _macro(report: dict) -> float:
    return report["macro_average_precision"] if report["macro_average_precision"] is not None else -1.0


def hybrid_member_weights(anomaly_weight: float) -> dict[str, float]:
    return {**{k: (1 - anomaly_weight) / len(ENSEMBLE_MEMBERS) for k in ENSEMBLE_MEMBERS}, "isolation_forest": anomaly_weight}


def compare_candidates(feature_set_name: str, train: pd.DataFrame, validation: pd.DataFrame) -> tuple[dict, dict, dict]:
    """Fit every candidate on train; tune the boosted families and the hybrid weight on validation.

    Returns (fitted models, validation results, config) where config holds what is needed to refit
    the same models later (tuned parameters and hybrid weight).
    """
    feature_set = FEATURE_SETS[feature_set_name]
    X, y = train[feature_set.columns], train["is_fraud"].to_numpy()
    X_val = validation[feature_set.columns]
    pos_weight = float((y == 0).sum() / max(1, (y == 1).sum()))
    fitted, results, params = {}, {}, {}

    def fit_and_score(name, estimator):
        started = time.perf_counter()
        model = fit_candidate(name, estimator, feature_set, X, y)
        seconds = round(time.perf_counter() - started, 1)
        return model, {**score_report(validation, model.predict_proba(X_val)[:, 1]), "fit_seconds": seconds}

    defaults = candidate_estimators(pos_weight)
    for name in ("random_forest", "xgboost", "lightgbm", "isolation_forest", "isolation_forest_by_type"):
        if name not in TUNING_SPACE:
            log(f"  {feature_set_name}: fitting {name}")
            fitted[name], results[name] = fit_and_score(name, defaults[name])
            continue
        trials, best = [], None
        for index, config in enumerate(tuning_trials(name, settings.TUNING_TRIALS, settings.RANDOM_STATE)):
            log(f"  {feature_set_name}: fitting {name} trial {index + 1}/{settings.TUNING_TRIALS}")
            model, report = fit_and_score(name, candidate_estimators(pos_weight, {name: config})[name])
            trials.append({"trial": index, "params": config or "defaults", "fit_seconds": report["fit_seconds"],
                           "macro_average_precision": report["macro_average_precision"]})
            if best is None or _macro(report) > _macro(best[1]):
                best = (model, report, config)
        fitted[name], results[name], params[name] = best
        results[name]["tuning"] = {"trials": trials, "selected_params": best[2] or "defaults",
                                   "rule": "highest validation macro PR-AUC; trial 0 = defaults; first trial wins ties"}

    fitted["soft_voting_ensemble"] = SoftVotingEnsemble({k: fitted[k] for k in ENSEMBLE_MEMBERS})
    supervised = fitted["soft_voting_ensemble"].predict_proba(X_val)[:, 1]
    results["soft_voting_ensemble"] = {**score_report(validation, supervised), "fit_seconds": None,
                                       "members": list(ENSEMBLE_MEMBERS)}

    anomaly = fitted["isolation_forest"].predict_proba(X_val)[:, 1]
    search = [(w, score_report(validation, (1 - w) * supervised + w * anomaly)) for w in HYBRID_WEIGHTS]
    weight, report = max(search, key=lambda item: _macro(item[1]))
    members = {**{k: fitted[k] for k in ENSEMBLE_MEMBERS}, "isolation_forest": fitted["isolation_forest"]}
    fitted[HYBRID] = SoftVotingEnsemble(members, hybrid_member_weights(weight))
    results[HYBRID] = {**report, "fit_seconds": None, "members": [*ENSEMBLE_MEMBERS, "isolation_forest"],
                       "anomaly_weight": weight,
                       "weight_search": [{"anomaly_weight": w, "macro_average_precision": r["macro_average_precision"]}
                                         for w, r in search],
                       "rule": "score = (1 - w) x soft-voting ensemble + w x Isolation Forest score; w chosen on validation"}
    return fitted, results, {"params": params, "hybrid_weight": weight}


def refit_weighted(model_name: str, feature_set_name: str, train: pd.DataFrame, weights: np.ndarray | None,
                   config: dict):
    """Refit a selected model (same tuned settings) with optional sample weights."""
    feature_set = FEATURE_SETS[feature_set_name]
    X, y = train[feature_set.columns], train["is_fraud"].to_numpy()
    estimators = candidate_estimators(float((y == 0).sum() / max(1, (y == 1).sum())), config["params"])

    def fit(name):
        return fit_candidate(name, estimators[name], feature_set, X, y, weights)

    if model_name == "soft_voting_ensemble":
        return SoftVotingEnsemble({k: fit(k) for k in ENSEMBLE_MEMBERS})
    if model_name == HYBRID:
        return SoftVotingEnsemble({k: fit(k) for k in (*ENSEMBLE_MEMBERS, "isolation_forest")},
                                  hybrid_member_weights(config["hybrid_weight"]))
    if model_name == NOVELTY_ENSEMBLE:
        member_weights = config["novelty_weights"]
        return SoftVotingEnsemble({k: fit(k) for k in member_weights}, member_weights)
    return fit(model_name)


def select_task_models(train: pd.DataFrame, validation: pd.DataFrame, threshold_split: pd.DataFrame,
                       test: pd.DataFrame) -> dict:
    """Per task: compare candidates on each of its feature sets, pick the best (model, feature set) on validation.

    Test-split ranking scores for every candidate are kept for reporting (ablation and paired bootstrap) only.
    """
    out = {"tasks": {}, "comparison": {}, "configs": {}, "test_scores": {}, "ablation": {}, "fitted": {},
           "novelty_selection": None}
    for task, feature_sets in TASK_FEATURE_SETS.items():
        block, best = {"by_feature_set": {}}, None
        for feature_set_name in feature_sets:
            log(f"Comparing candidates for {feature_set_name}")
            fitted, results, config = compare_candidates(feature_set_name, train, validation)
            selected = max(results, key=lambda name: _macro(results[name]))
            block["by_feature_set"][feature_set_name] = {"candidates": results, "best": selected}
            columns = FEATURE_SETS[feature_set_name].columns
            scores = {name: model.predict_proba(test[columns])[:, 1] for name, model in fitted.items()}
            out["test_scores"][feature_set_name] = scores
            out["ablation"][feature_set_name] = {"model": selected, **score_report(test, scores[selected])}
            # A feature set must beat the simpler one strictly, so ties keep the set without history.
            if best is None or _macro(results[selected]) > _macro(best["results"][best["selected"]]):
                best = {"feature_set": feature_set_name, "selected": selected, "results": results,
                        "fitted": fitted, "config": config}
        rule = (f"highest macro-average (per-source) PR-AUC on the validation split across models and "
                f"feature sets {', '.join(feature_sets)}; on ties the earlier (simpler) feature set wins")
        config = {**best["config"], "feature_set": best["feature_set"]}
        if task == "post_transaction":
            # Stage 2 for the served task: within the chosen feature set, select the model by
            # leave-one-fraud-type-out validation, so novel-pattern detection is part of the choice.
            log(f"Novelty-aware selection on {best['feature_set']}")
            design = pd.concat([validation, threshold_split], ignore_index=True)
            ensemble, report, novelty_test = novelty_aware_selection(
                best["feature_set"], train, design, test, best["fitted"], best["config"])
            objectives = {name: c["design"]["objective"] for name, c in report["candidates"].items()}
            winner = max(objectives, key=objectives.get)
            report.update({"design_objective": objectives, "selected": winner,
                           "selected_by_known_fraud_only": best["selected"]})
            best["fitted"][NOVELTY_ENSEMBLE] = ensemble
            columns = FEATURE_SETS[best["feature_set"]].columns
            best["results"][NOVELTY_ENSEMBLE] = {
                **score_report(validation, ensemble.predict_proba(validation[columns])[:, 1]), "fit_seconds": None,
                "members": list(report["selected_weights"]), "weights": report["selected_weights"],
                "rule": "weights chosen by leave-one-fraud-type-out validation (see novelty_experiment)"}
            out["test_scores"][best["feature_set"]][NOVELTY_ENSEMBLE] = novelty_test[NOVELTY_ENSEMBLE]
            best["selected"] = winner
            config["novelty_weights"] = report["selected_weights"]
            out["novelty_selection"] = report
            rule += ("; then, within that feature set, the highest leave-one-fraud-type-out objective on the "
                     "validation and threshold rows (mean of known-fraud macro PR-AUC and PR-AUC on each withheld "
                     "PaySim fraud type)")
        block.update({
            "candidates": best["results"], "selected": best["selected"], "selected_feature_set": best["feature_set"],
            "selection_rule": rule,
        })
        out["comparison"][task] = block
        out["configs"][task] = config
        out["fitted"][task] = best["fitted"]
        out["tasks"][task] = finalize(best["selected"], best["fitted"][best["selected"]], best["feature_set"],
                                      validation, threshold_split)
    return out


def _novelty_scopes(frame: pd.DataFrame) -> dict[str, np.ndarray]:
    """Row positions used to score each withheld fraud type: rows of that source, minus fraud of the other types."""
    scopes = {}
    for source, held_type in NOVELTY_TYPES:
        in_source = (frame["source"] == source).to_numpy()
        other_fraud = (frame["is_fraud"] == 1).to_numpy() & (frame["txn_type"] != held_type).to_numpy()
        scopes[f"{source}:{held_type}"] = np.flatnonzero(in_source & ~other_fraud)
    return scopes


def _known_macro(frame: pd.DataFrame, score: np.ndarray) -> float:
    y, src = frame["is_fraud"].to_numpy(), frame["source"].to_numpy()
    values = [fast_average_precision(y[src == s], score[src == s]) for s in SOURCES]
    return float(np.mean([v for v in values if v is not None]))


def _novelty_report(weights: np.ndarray, known: np.ndarray, held: dict[str, np.ndarray], frame: pd.DataFrame,
                    scopes: dict[str, np.ndarray]) -> dict:
    """Known-fraud macro PR-AUC, PR-AUC on each withheld type, and their mean (the selection objective)."""
    y = frame["is_fraud"].to_numpy()
    report = {"known_fraud_macro_pr_auc": _known_macro(frame, known @ weights)}
    for name, rows in scopes.items():
        report[f"unseen_{name}_pr_auc"] = fast_average_precision(y[rows], (held[name] @ weights)[rows])
    report["objective"] = float(np.mean(list(report.values())))
    return {k: _r(v) for k, v in report.items()}


def _weight_grid() -> list[np.ndarray]:
    """Random Forest stays the anchor (weight >= 0.5); boosted members and the type-wise Isolation Forest get
    smaller shares. The first vector is Random Forest alone, so the search can never select something worse
    than the baseline on the design rows; ties keep the earlier (simpler) vector."""
    step = NOVELTY_GRID["step"]
    grid = []
    for anomaly in np.arange(0, NOVELTY_GRID["isolation_forest_by_type"] + 1e-9, step):
        for xgb in np.arange(0, NOVELTY_GRID["xgboost"] + 1e-9, step):
            for lgbm in np.arange(0, NOVELTY_GRID["lightgbm"] + 1e-9, step):
                rf = 1 - anomaly - xgb - lgbm
                if rf >= NOVELTY_GRID["random_forest_min"] - 1e-9:
                    grid.append(np.round([rf, xgb, lgbm, anomaly, 0.0], 4))
    return grid


def novelty_aware_selection(feature_set_name: str, train: pd.DataFrame, design: pd.DataFrame, test: pd.DataFrame,
                            fitted: dict, config: dict) -> tuple[SoftVotingEnsemble, dict, dict[str, np.ndarray]]:
    """Choose the served ensemble by leave-one-fraud-type-out validation (Objective 1: novel pattern detection).

    For each PaySim fraud type, every member is refitted on the training rows without that type and scored on
    the design rows (validation + threshold). Member weights maximise the mean of known-fraud macro PR-AUC and
    the PR-AUC on each withheld type. The test split is scored only for reporting, after the weights are fixed.
    Returns the ensemble (members fitted on all training rows), the report, and test scores per candidate.
    """
    feature_set = FEATURE_SETS[feature_set_name]
    columns = feature_set.columns

    def matrix(models: dict, frame: pd.DataFrame) -> np.ndarray:
        return np.column_stack([models[m].predict_proba(frame[columns])[:, 1] for m in NOVELTY_COLUMNS])

    frames = {"design": design.reset_index(drop=True), "test": test.reset_index(drop=True)}
    known = {split: matrix(fitted, frame) for split, frame in frames.items()}
    held = {split: {} for split in frames}
    removed = {}
    for source, held_type in NOVELTY_TYPES:
        name = f"{source}:{held_type}"
        drop = ((train["source"] == source) & (train["txn_type"] == held_type) & (train["is_fraud"] == 1)).to_numpy()
        removed[name] = int(drop.sum())
        subset = train.loc[~drop].reset_index(drop=True)
        X, y = subset[columns], subset["is_fraud"].to_numpy()
        estimators = candidate_estimators(float((y == 0).sum() / max(1, (y == 1).sum())), config["params"])
        log(f"  novelty selection: refitting members without {name} fraud ({removed[name]} rows removed)")
        models = {m: fit_candidate(m, estimators[m], feature_set, X, y) for m in NOVELTY_COLUMNS}
        for split, frame in frames.items():
            held[split][name] = matrix(models, frame)
    scopes = {split: _novelty_scopes(frame) for split, frame in frames.items()}

    log("  novelty selection: searching member weights on the design rows")
    grid = _weight_grid()
    objectives = [_novelty_report(w, known["design"], held["design"], frames["design"], scopes["design"])["objective"]
                  for w in grid]
    chosen = grid[int(np.argmax(objectives))]  # argmax returns the first maximum, so ties keep the simpler vector

    third = 1 / len(ENSEMBLE_MEMBERS)
    w_hybrid = config["hybrid_weight"]
    vectors = {
        "random_forest": [1, 0, 0, 0, 0], "xgboost": [0, 1, 0, 0, 0], "lightgbm": [0, 0, 1, 0, 0],
        "isolation_forest": [0, 0, 0, 0, 1], "isolation_forest_by_type": [0, 0, 0, 1, 0],
        "soft_voting_ensemble": [third, third, third, 0, 0],
        HYBRID: [(1 - w_hybrid) * third] * 3 + [0, w_hybrid],
        NOVELTY_ENSEMBLE: list(chosen),
    }
    vectors = {k: np.asarray(v, dtype=float) for k, v in vectors.items()}
    candidates = {
        name: {"weights": {m: _r(float(w), 4) for m, w in zip(NOVELTY_COLUMNS, vector) if w > 0},
               "design": _novelty_report(vector, known["design"], held["design"], frames["design"], scopes["design"]),
               "test": _novelty_report(vector, known["test"], held["test"], frames["test"], scopes["test"])}
        for name, vector in vectors.items()
    }

    log("  novelty selection: paired bootstrap against Random Forest (test split, reporting only)")
    compared = ("random_forest", "soft_voting_ensemble", HYBRID, NOVELTY_ENSEMBLE)
    test_frame = frames["test"]
    bootstraps = {"known_fraud": paired_model_bootstrap(
        test_frame, {n: known["test"] @ vectors[n] for n in compared}, "random_forest")}
    for name, rows in scopes["test"].items():
        bootstraps[f"unseen_{name}"] = paired_model_bootstrap(
            test_frame.iloc[rows].reset_index(drop=True),
            {n: (held["test"][name] @ vectors[n])[rows] for n in compared}, "random_forest")

    weights = {m: float(w) for m, w in zip(NOVELTY_COLUMNS, chosen) if w > 0}
    ensemble = SoftVotingEnsemble({m: fitted[m] for m in weights}, weights)
    report = {
        "rule": "Weights maximise, on the design rows (validation + threshold splits), the mean of known-fraud macro "
                "PR-AUC and the PR-AUC on each PaySim fraud type withheld from training in turn. Random Forest keeps "
                "a weight of at least 0.5; the grid starts at Random Forest alone, so the search cannot do worse "
                "than the baseline on the design rows. Members of the served ensemble are fitted on all training rows.",
        "feature_set": feature_set_name,
        "withheld_types": removed,
        "weight_grid": {**NOVELTY_GRID, "vectors_searched": len(grid)},
        "selected_weights": {m: _r(w, 4) for m, w in weights.items()},
        "candidates": candidates,
        "test_vs_random_forest": bootstraps,
        "scope": "Unseen-type PR-AUC is measured on rows of that source, with fraud of the other type removed, so "
                 "the only positives are the type withheld from training. MoMTSim has one fraud type, so it "
                 "contributes only to the known-fraud term.",
    }
    test_scores = {name: known["test"] @ vector for name, vector in vectors.items()}
    return ensemble, report, test_scores
