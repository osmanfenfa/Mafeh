"""Tests for the pooled dataset, leakage controls, fairness metrics, explanations and API."""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from app.auth import require_api_key
from app.config import settings
from app.fairness import evaluate_attribute, reweighing_weights
from app.main import _validate_and_build_input
from app.modeling import DecisionModel, IsolationForestScorer, SoftVotingEnsemble, fit_isotonic
from app.models.train import best_f1_threshold, decision_metrics, fast_average_precision, finalize
from app.utils import (
    FEATURE_SETS, HISTORY_NUMERIC, POOLED_SCHEMA, POST_TXN_NUMERIC, SIM_DEMOGRAPHIC_COLUMNS, account_token,
    build_pipeline, engineer_features, harmonize_raw,
)
from scripts.build_pooled_dataset import assign_splits, history_features, simulate_demographics


def _paysim_raw(n=40):
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "step": np.repeat(np.arange(1, n // 4 + 1), 4),
        "type": rng.choice(["CASH_IN", "CASH_OUT", "TRANSFER", "PAYMENT"], n),
        "amount": rng.uniform(10, 1000, n),
        "nameOrig": [f"C{i % 9}" for i in range(n)],
        "oldbalanceOrg": rng.uniform(0, 5000, n), "newbalanceOrig": rng.uniform(0, 5000, n),
        "nameDest": [("M" if i % 3 == 0 else "C") + str(i) for i in range(n)],
        "oldbalanceDest": rng.uniform(0, 5000, n), "newbalanceDest": rng.uniform(0, 5000, n),
        "isFraud": (np.arange(n) % 5 == 0).astype(int),
    })


def _synthetic_frame(n=600, seed=1):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({
        "source": rng.choice(["paysim", "momtsim"], n), "txn_type": rng.choice(["TRANSFER", "PAYMENT"], n),
        "counterparty_type": rng.choice(["Customer", "Merchant_or_Agent"], n),
        "amount": rng.uniform(1, 1000, n), "hour_of_day": rng.integers(0, 24, n),
        "sender_balance_before": rng.uniform(0, 2000, n), "sender_balance_after": rng.uniform(0, 2000, n),
        "recipient_balance_before": rng.uniform(0, 2000, n), "recipient_balance_after": rng.uniform(0, 2000, n),
    })
    frame = engineer_features(frame)
    frame["is_fraud"] = ((frame["amount"] > 700) & (frame["txn_type"] == "TRANSFER")).astype(int)
    return frame


class HarmonisationTests(unittest.TestCase):
    def test_paysim_and_momtsim_map_to_shared_vocabulary(self):
        paysim = harmonize_raw(_paysim_raw(), "paysim")
        self.assertTrue(set(paysim["counterparty_type"]) <= {"Customer", "Merchant_or_Agent"})
        momtsim_raw = pd.DataFrame({
            "step": [0, 0, 1], "transactionType": ["DEPOSIT", "WITHDRAWAL", "DEBIT"], "amount": [1.0, 2.0, 3.0],
            "initiator": ["4537027967639631"] * 3, "recipient": ["25-0000401", "25-0000402-0001", "B12-0000001"],
            "oldBalInitiator": [1.0] * 3, "newBalInitiator": [0.0] * 3, "oldBalRecipient": [0.0] * 3,
            "newBalRecipient": [1.0] * 3, "isFraud": [0, 0, 0],
        })
        momtsim = harmonize_raw(momtsim_raw, "momtsim")
        self.assertEqual(list(momtsim["txn_type"]), ["CASH_IN", "CASH_OUT", "DEBIT"])
        self.assertEqual(list(momtsim["counterparty_type"]), ["Merchant_or_Agent", "Merchant_or_Agent", "Bank"])

    def test_derived_balance_features(self):
        row = engineer_features(pd.DataFrame([{
            "source": "paysim", "txn_type": "transfer", "counterparty_type": "Customer", "amount": 100.0,
            "sender_balance_before": 500.0, "sender_balance_after": 400.0,
            "recipient_balance_before": 0.0, "recipient_balance_after": 50.0, "hour_of_day": 3,
        }])).iloc[0]
        self.assertEqual(row["txn_type"], "TRANSFER")
        self.assertEqual(row["sender_balance_error"], 0.0)
        self.assertEqual(row["recipient_balance_error"], 50.0)

    def test_tokens_are_stable_source_scoped_and_do_not_contain_raw_ids(self):
        ids = pd.Series(["C123", "C123", "C999"])
        first, second = account_token(ids, "paysim", "salt"), account_token(ids, "paysim", "salt")
        self.assertEqual(list(first), list(second))
        self.assertEqual(first[0], first[1])
        self.assertNotEqual(first[0], account_token(ids, "momtsim", "salt")[0])
        self.assertTrue(all("C123" not in token for token in first))


class LeakageControlTests(unittest.TestCase):
    def test_pre_authorisation_excludes_every_post_transaction_field(self):
        for name in ("pre_authorisation", "pre_authorisation_history"):
            self.assertFalse(set(FEATURE_SETS[name].columns) & set(POST_TXN_NUMERIC), name)
        self.assertTrue(set(POST_TXN_NUMERIC) <= set(FEATURE_SETS["post_transaction"].columns))
        self.assertTrue(set(HISTORY_NUMERIC) <= set(FEATURE_SETS["post_transaction_history"].columns))

    def test_history_uses_only_strictly_earlier_steps(self):
        frame = pd.DataFrame({"step": [1, 1, 2, 3, 3, 5], "sender_code": [0, 0, 0, 1, 0, 0],
                              "recipient_code": [9, 8, 9, 9, 9, 7], "amount": [10.0, 20, 30, 5, 40, 50]})
        h = pd.DataFrame(history_features(frame))
        self.assertEqual(list(h["sender_prior_txn_count"]), [0, 0, 2, 0, 3, 4])   # same-step rows never counted
        self.assertEqual(list(h["sender_hours_since_last"]), [-1, -1, 1, -1, 1, 2])
        self.assertAlmostEqual(h["sender_prior_mean_amount"][4], 20.0)
        self.assertEqual(list(h["pair_prior_txn_count"]), [0, 0, 1, 0, 2, 0])
        self.assertEqual(list(h["recipient_prior_txn_count"]), [0, 0, 1, 2, 2, 0])
        # Changing a later row (or a label) must not change earlier rows' history.
        later = frame.copy()
        later.loc[5, "amount"] = 1e6
        pd.testing.assert_frame_equal(pd.DataFrame(history_features(later)).iloc[:5], h.iloc[:5])

    def test_missing_history_means_no_earlier_transaction(self):
        row = engineer_features(pd.DataFrame([{"amount": 50.0, "sender_balance_before": 100.0, "sender_balance_after": 50.0,
                                               "recipient_balance_before": 0.0, "recipient_balance_after": 50.0,
                                               "sender_hours_since_last": 7}])).iloc[0]
        self.assertEqual(row["sender_prior_txn_count"], 0)
        self.assertEqual(row["sender_hours_since_last"], -1)
        self.assertEqual(row["amount_to_sender_prior_mean"], -1)
        row = engineer_features(pd.DataFrame([{"amount": 50.0, "sender_balance_before": 0.0, "sender_balance_after": 0.0,
                                               "recipient_balance_before": 0.0, "recipient_balance_after": 0.0,
                                               "sender_prior_txn_count": 4, "sender_prior_mean_amount": 25.0}])).iloc[0]
        self.assertAlmostEqual(row["amount_to_sender_prior_mean"], 2.0)

    def test_no_feature_set_uses_demographics_tokens_or_labels(self):
        forbidden = set(SIM_DEMOGRAPHIC_COLUMNS) | {"sender_token", "is_fraud", "split", "amount_band", "step"}
        for feature_set in FEATURE_SETS.values():
            self.assertFalse(forbidden & set(feature_set.columns), feature_set.name)
        self.assertFalse({f["name"] for f in POOLED_SCHEMA.input_fields} & set(SIM_DEMOGRAPHIC_COLUMNS))

    def test_splits_are_chronological_and_never_divide_a_step(self):
        frame = pd.DataFrame({"step": np.repeat(np.arange(100), 10)})
        split, bounds = assign_splits(frame)
        frame["split"] = split
        order = ["train", "validation", "threshold", "test"]
        for earlier, later in zip(order, order[1:]):
            self.assertLess(frame.loc[frame["split"] == earlier, "step"].max(), frame.loc[frame["split"] == later, "step"].min())
        self.assertTrue((frame.groupby("step")["split"].nunique() == 1).all())
        self.assertAlmostEqual((frame["split"] == "train").mean(), 0.60, delta=0.02)

    def test_threshold_comes_from_threshold_split_without_refit(self):
        frame = _synthetic_frame()
        fs = FEATURE_SETS["post_transaction"]
        from sklearn.ensemble import RandomForestClassifier
        model = build_pipeline(fs, RandomForestClassifier(n_estimators=10, random_state=0)).fit(frame[fs.columns], frame["is_fraud"])
        validation, threshold_split = _synthetic_frame(seed=2), _synthetic_frame(seed=3)
        dm = finalize("random_forest", model, "post_transaction", validation, threshold_split)
        expected = best_f1_threshold(threshold_split["is_fraud"], dm.probability(threshold_split))
        self.assertAlmostEqual(dm.threshold, expected)
        self.assertIs(dm.model, model)


class SimulatedDemographicsTests(unittest.TestCase):
    def _accounts(self, n=4000):
        rng = np.random.default_rng(5)
        return pd.DataFrame({"sender_token": [f"{i:016x}" for i in range(n)], "step": np.arange(n),
                             "sender_balance_before": rng.uniform(0, 1000, n)})

    def test_assignment_is_deterministic_and_matches_marginals(self):
        frame = self._accounts()
        a, b = simulate_demographics(frame, "paysim"), simulate_demographics(frame, "paysim")
        pd.testing.assert_frame_equal(a, b)
        self.assertAlmostEqual((a["simA_residence"] == "rural").mean(), 0.591, delta=0.03)
        self.assertAlmostEqual((a["simA_sex"] == "female").mean(), 0.508, delta=0.03)
        self.assertAlmostEqual((a["simB_income_band"] == "low").mean(), 1 / 3, delta=0.01)

    def test_scenario_c_is_linked_to_transfer_reliance(self):
        frame = self._accounts()
        rng = np.random.default_rng(9)
        frame = pd.concat([frame.assign(txn_type="PAYMENT")] * 3, ignore_index=True)
        heavy = frame["sender_token"].isin(frame["sender_token"].unique()[:2000])
        frame.loc[heavy & (rng.random(len(frame)) < 0.8), "txn_type"] = "TRANSFER"
        demo = simulate_demographics(frame, "paysim")
        relies = demo["transfer_share_percentile"] >= 0.5
        gap = (demo.loc[relies, "simC_residence"] == "rural").mean() - (demo.loc[~relies, "simC_residence"] == "rural").mean()
        self.assertGreater(gap, 0.2)
        low = (demo.loc[relies, "simC_income_band"] == "low").mean() - (demo.loc[~relies, "simC_income_band"] == "low").mean()
        self.assertGreater(low, 0.2)

    def test_scenario_b_is_linked_to_balance_and_scenario_a_is_not(self):
        demo = simulate_demographics(self._accounts(), "paysim")
        low = demo["first_balance_percentile"] < 0.5
        b_gap = (demo.loc[low, "simB_residence"] == "rural").mean() - (demo.loc[~low, "simB_residence"] == "rural").mean()
        a_gap = (demo.loc[low, "simA_residence"] == "rural").mean() - (demo.loc[~low, "simA_residence"] == "rural").mean()
        self.assertGreater(b_gap, 0.15)
        self.assertLess(abs(a_gap), 0.05)


class FairnessMetricTests(unittest.TestCase):
    def test_rates_report_denominators_and_undefined_values(self):
        report = evaluate_attribute([1, 0, 0, 0], [1, 0, 1, 0], pd.Series(["A", "A", "B", "B"]))
        self.assertEqual(report["primary_metric"], "false_positive_rate_difference")
        self.assertIsNone(report["groups"]["B"]["true_positive_rate"])
        self.assertIn("B", report["undefined_rates"])
        self.assertEqual(report["groups"]["B"]["negative_count"], 2)
        self.assertAlmostEqual(report["false_positive_rate_difference"], 0.5)

    def test_reweighing_makes_group_and_label_independent(self):
        y = np.array([1, 1, 1, 0, 0, 0, 0, 0, 1, 0])
        groups = pd.Series(list("AAAAABBBBB"))
        weights = reweighing_weights(y, groups)
        frame = pd.DataFrame({"y": y, "g": groups, "w": weights})
        rate = frame.groupby("g").apply(lambda f: np.average(f["y"], weights=f["w"]), include_groups=False)
        self.assertAlmostEqual(rate["A"], rate["B"])
        self.assertAlmostEqual(weights.mean(), 1.0)

    def test_decision_metrics_alert_volume(self):
        result = decision_metrics([1, 0, 0, 0], [0.9, 0.8, 0.1, 0.1], 0.5)
        self.assertEqual(result["alerts_per_10k_transactions"], 5000.0)
        self.assertEqual(result["false_positive_rate"], round(1 / 3, 6))


class MitigationTests(unittest.TestCase):
    def test_threshold_optimizer_leaves_fraud_free_groups_on_the_baseline_threshold(self):
        from sklearn.ensemble import RandomForestClassifier
        from app.models.train import threshold_optimizer

        def frame(seed):
            f = _synthetic_frame(1500, seed)
            f["group"] = np.where(f["txn_type"] == "PAYMENT", "no_fraud", np.where(f["source"] == "paysim", "A", "B"))
            return f

        fs = FEATURE_SETS["post_transaction"]
        train, validation, threshold_split, test = (frame(s) for s in (1, 2, 3, 4))
        model = build_pipeline(fs, RandomForestClassifier(n_estimators=20, random_state=0)).fit(train[fs.columns], train["is_fraud"])
        dm = finalize("random_forest", model, "post_transaction", validation, threshold_split)
        adjusted = threshold_optimizer(dm, threshold_split, test, "group", ["A", "B"])
        untouched = (test["group"] == "no_fraud").to_numpy()
        np.testing.assert_array_equal(adjusted[untouched], dm.decide(test)[untouched])
        self.assertEqual(len(adjusted), len(test))


class ModelAndExplanationTests(unittest.TestCase):
    def test_isolation_forest_scores_are_bounded(self):
        X = np.random.default_rng(0).normal(size=(200, 3))
        scores = IsolationForestScorer(n_estimators=20, random_state=0).fit(X).predict_proba(X)[:, 1]
        self.assertTrue(((scores >= 0) & (scores <= 1)).all())

    def test_isolation_forest_is_fitted_on_legitimate_rows_only(self):
        from app.modeling import fit_candidate
        frame = _synthetic_frame(400)
        fs = FEATURE_SETS["post_transaction"]
        model = fit_candidate("isolation_forest", IsolationForestScorer(n_estimators=10, random_state=0), fs,
                              frame[fs.columns], frame["is_fraud"].to_numpy())
        imputer = model.named_steps["preprocessor"].named_transformers_["numeric"]
        legit = frame.loc[frame["is_fraud"] == 0, list(fs.numeric)]
        np.testing.assert_allclose(imputer.statistics_, legit.median().to_numpy())

    def test_typewise_isolation_forest_fits_one_forest_per_kind_on_legitimate_rows(self):
        from app.modeling import TypewiseIsolationForest, fit_candidate
        frame = _synthetic_frame(1200)
        fs = FEATURE_SETS["post_transaction"]
        model = fit_candidate("isolation_forest_by_type", TypewiseIsolationForest(n_estimators=10, min_rows=50,
                                                                                 random_state=0),
                              fs, frame[fs.columns], frame["is_fraud"].to_numpy())
        forest = model.named_steps["classifier"]
        self.assertEqual(len(forest.forests_), frame.loc[frame["is_fraud"] == 0].groupby(["source", "txn_type"]).ngroups)
        imputer = model.named_steps["preprocessor"].named_transformers_["numeric"]
        legit = frame.loc[frame["is_fraud"] == 0, list(fs.numeric)]
        np.testing.assert_allclose(imputer.statistics_, legit.median().to_numpy())  # fitted on legitimate rows only
        scores = model.predict_proba(frame[fs.columns])[:, 1]
        self.assertTrue(((scores >= 0) & (scores <= 1)).all())
        unseen = frame.head(5).copy()
        unseen["txn_type"] = "DEBIT"  # a kind never seen in training falls back to the all-rows forest
        self.assertTrue(np.isfinite(model.predict_proba(unseen[fs.columns])[:, 1]).all())

    def test_novelty_weight_grid_starts_at_random_forest_and_sums_to_one(self):
        from app.models.train import NOVELTY_GRID, _weight_grid
        grid = _weight_grid()
        np.testing.assert_allclose(grid[0], [1, 0, 0, 0, 0])
        for w in grid:
            self.assertAlmostEqual(float(w.sum()), 1.0, places=6)
            self.assertGreaterEqual(w[0], NOVELTY_GRID["random_forest_min"] - 1e-9)
            self.assertEqual(w[4], 0.0)  # the global Isolation Forest is not part of the novelty ensemble

    def test_novelty_scopes_keep_only_the_withheld_fraud_type(self):
        from app.models.train import _novelty_scopes
        frame = pd.DataFrame({"source": ["paysim"] * 4 + ["momtsim"], "is_fraud": [1, 1, 0, 0, 1],
                              "txn_type": ["CASH_OUT", "TRANSFER", "CASH_OUT", "PAYMENT", "TRANSFER"]})
        scopes = _novelty_scopes(frame)
        self.assertEqual(scopes["paysim:CASH_OUT"].tolist(), [0, 2, 3])
        self.assertEqual(scopes["paysim:TRANSFER"].tolist(), [1, 2, 3])

    def test_novelty_ensemble_with_typewise_forest_shap_is_additive(self):
        from sklearn.ensemble import RandomForestClassifier
        from app.explain import ModelExplainer
        from app.modeling import TypewiseIsolationForest, fit_candidate
        frame = _synthetic_frame(600)
        fs = FEATURE_SETS["post_transaction"]
        X, y = frame[fs.columns], frame["is_fraud"].to_numpy()
        members = {
            "random_forest": fit_candidate("random_forest", RandomForestClassifier(n_estimators=10, max_depth=5,
                                                                                   random_state=0), fs, X, y),
            "isolation_forest_by_type": fit_candidate("isolation_forest_by_type", TypewiseIsolationForest(
                n_estimators=10, min_rows=50, random_state=0), fs, X, y),
        }
        dm = DecisionModel("novelty_weighted_ensemble", "post_transaction",
                           SoftVotingEnsemble(members, {"random_forest": 0.9, "isolation_forest_by_type": 0.1}))
        explainer = ModelExplainer(dm, frame.sample(30, random_state=0))
        self.assertLess(float(explainer.additivity_error(frame.head(10)).max()), 0.01)

    def test_fast_average_precision_matches_sklearn(self):
        from sklearn.metrics import average_precision_score
        rng = np.random.default_rng(3)
        y = (rng.random(2000) < 0.1).astype(int)
        score = np.round(rng.random(2000) + 0.3 * y, 2)  # rounded: includes tied scores
        self.assertAlmostEqual(fast_average_precision(y, score), average_precision_score(y, score), places=10)

    def test_tuning_trial_zero_is_defaults(self):
        from app.modeling import tuning_trials
        trials = tuning_trials("lightgbm", 4, 0)
        self.assertEqual(trials[0], {})
        self.assertEqual(len(trials), len({str(sorted(t.items())) for t in trials}))

    def test_weighted_hybrid_shap_is_additive(self):
        from lightgbm import LGBMClassifier
        from sklearn.ensemble import RandomForestClassifier
        from app.explain import ModelExplainer
        frame = _synthetic_frame(500)
        fs = FEATURE_SETS["post_transaction"]
        members = {"random_forest": build_pipeline(fs, RandomForestClassifier(n_estimators=10, max_depth=5, random_state=0)),
                   "lightgbm": build_pipeline(fs, LGBMClassifier(n_estimators=15, verbosity=-1, random_state=0))}
        members = {k: m.fit(frame[fs.columns], frame["is_fraud"]) for k, m in members.items()}
        dm = DecisionModel("hybrid", "post_transaction", SoftVotingEnsemble(members, {"random_forest": 0.8, "lightgbm": 0.2}))
        explainer = ModelExplainer(dm, frame.sample(40, random_state=0))
        self.assertLess(float(explainer.additivity_error(frame.head(30)).max()), 0.01)

    def test_ensemble_shap_is_additive_in_probability_space(self):
        from lightgbm import LGBMClassifier
        from sklearn.ensemble import RandomForestClassifier
        from xgboost import XGBClassifier
        from app.explain import ModelExplainer

        frame = _synthetic_frame(800)
        fs = FEATURE_SETS["post_transaction"]
        members = {
            "random_forest": RandomForestClassifier(n_estimators=15, max_depth=6, random_state=0),
            "xgboost": XGBClassifier(n_estimators=20, max_depth=3, random_state=0),
            "lightgbm": LGBMClassifier(n_estimators=20, verbosity=-1, random_state=0),
        }
        fitted = {k: build_pipeline(fs, m).fit(frame[fs.columns], frame["is_fraud"]) for k, m in members.items()}
        dm = DecisionModel("soft_voting_ensemble", "post_transaction", SoftVotingEnsemble(fitted))
        dm.calibrator = fit_isotonic(dm.raw_score(frame), frame["is_fraud"])
        explainer = ModelExplainer(dm, frame.sample(50, random_state=0))
        errors = explainer.additivity_error(frame.head(40))
        self.assertLess(float(errors.max()), 0.01)


class ExplanationTextTests(unittest.TestCase):
    def test_history_sentences_are_plain_and_handle_no_history(self):
        from app.explain_text import _describe
        row = {"amount": 10.0, "sender_prior_txn_count": 0, "sender_hours_since_last": -1,
               "amount_to_sender_prior_mean": -1, "pair_prior_txn_count": 3, "recipient_prior_txn_count": 1}
        self.assertIn("no earlier transaction", _describe("sender_prior_txn_count", row, {}, "harmonised")[2])
        self.assertIn("no earlier amount", _describe("amount_to_sender_prior_mean", row, {}, "harmonised")[2])
        self.assertIn("3 times before", _describe("pair_prior_txn_count", row, {}, "harmonised")[2])
        self.assertIn("1 earlier transaction.", _describe("recipient_prior_txn_count", row, {}, "harmonised")[2])


class ExplanationSourceTests(unittest.TestCase):
    def test_simulator_contribution_moves_into_the_starting_risk(self):
        from app.explain_text import explain_risk
        columns = ["source", "amount", "sender_balance_before"]
        row = {"source": "momtsim", "amount": 100.0, "sender_balance_before": 500.0}
        result = explain_risk([0.10, 0.05, -0.02], base_raw=0.2, raw=0.33, calibrator=None, columns=columns,
                              row=row, original={}, fmt="harmonised")
        self.assertNotIn("Simulator format", [f["field"] for f in result["factors"]])
        self.assertAlmostEqual(result["starting_risk_percent"], 30.0)
        total = result["starting_risk_percent"] + sum(f["points"] for f in result["factors"]) + result["other_factors_points"]
        self.assertAlmostEqual(total, result["risk_percent"], delta=0.2)
        self.assertTrue(result["summary"][0].startswith("A typical MoMTSim transaction"))

    def test_starting_risk_stays_a_valid_risk_under_steep_calibration(self):
        from app.explain_text import explain_risk

        class Steep:  # flat near zero, then a sharp rise, like isotonic calibration on rare fraud
            def predict(self, values):
                return [min(1.0, max(0.0, (v - 0.3) * 4)) for v in values]

        columns = ["source", "txn_type", "amount"]
        row = {"source": "paysim", "txn_type": "TRANSFER", "amount": 181.0}
        result = explain_risk([-0.15, 0.40, 0.25], base_raw=0.35, raw=0.85, calibrator=Steep(), columns=columns,
                              row=row, original={}, fmt="harmonised")
        self.assertGreaterEqual(result["starting_risk_percent"], 0.0)
        self.assertLessEqual(result["starting_risk_percent"], 100.0)
        total = result["starting_risk_percent"] + sum(f["points"] for f in result["factors"]) + result["other_factors_points"]
        self.assertAlmostEqual(total, result["risk_percent"], delta=0.2)


class RateLimiterTests(unittest.TestCase):
    def test_bucket_allows_burst_then_refuses_and_can_be_disabled(self):
        from app.auth import RateLimiter
        saved = settings.API_RATE_LIMIT_PER_MINUTE, settings.API_RATE_BURST
        try:
            settings.API_RATE_LIMIT_PER_MINUTE, settings.API_RATE_BURST = 60, 3
            limiter = RateLimiter()
            self.assertEqual([limiter.take("a") for _ in range(3)], [None, None, None])
            wait = limiter.take("a")
            self.assertIsNotNone(wait)
            self.assertGreater(wait, 0)
            self.assertIsNone(limiter.take("b"))  # buckets are per client
            settings.API_RATE_LIMIT_PER_MINUTE = 0
            self.assertIsNone(limiter.take("a"))
        finally:
            settings.API_RATE_LIMIT_PER_MINUTE, settings.API_RATE_BURST = saved


class ApiInputTests(unittest.TestCase):
    def test_input_validation_rejects_nonfinite_out_of_range_and_unknown_categories(self):
        base = {"source": "paysim", "txn_type": "TRANSFER", "counterparty_type": "Customer"}
        _, nonfinite = _validate_and_build_input(POOLED_SCHEMA, {**base, "amount": "NaN"})
        _, too_big = _validate_and_build_input(POOLED_SCHEMA, {**base, "amount": "1e20"})
        _, bad_type = _validate_and_build_input(POOLED_SCHEMA, {**base, "amount": "10", "txn_type": "UNKNOWN"})
        self.assertTrue(any("finite" in p for p in nonfinite))
        self.assertTrue(any("at most" in p for p in too_big))
        self.assertTrue(any("listed options" in p for p in bad_type))

    def test_bearer_auth_rejects_wrong_token(self):
        from fastapi import HTTPException
        from starlette.requests import Request

        original = settings.API_KEY
        try:
            settings.API_KEY = "test-only-token"
            scope = {"type": "http", "headers": [(b"authorization", b"Bearer wrong")], "method": "GET",
                     "path": "/api/schema", "query_string": b"", "server": ("t", 80), "client": ("t", 1), "scheme": "http"}
            with self.assertRaises(HTTPException) as caught:
                require_api_key(Request(scope))
            self.assertEqual(caught.exception.status_code, 401)
        finally:
            settings.API_KEY = original


@unittest.skipUnless(settings.is_trained("pooled"), "requires a trained pooled model (python train.py)")
class ApiIntegrationTests(unittest.TestCase):
    def setUp(self):
        from fastapi.testclient import TestClient
        from app.main import app

        from unittest import mock
        from app import database

        # Never write test predictions to a real database: simulate it being unavailable.
        for name in ("save_prediction", "save_predictions_bulk"):
            patcher = mock.patch.object(database, name, side_effect=database.DatabaseUnavailableError("test"))
            patcher.start()
            self.addCleanup(patcher.stop)
        self.original = settings.API_KEY
        settings.API_KEY = "integration-test-token"
        self.client = TestClient(app)
        self.headers = {"Authorization": "Bearer integration-test-token"}
        self.payload = {"source": "paysim", "txn_type": "TRANSFER", "counterparty_type": "Customer",
                        "amount": 181.0, "sender_balance_before": 181.0, "sender_balance_after": 0.0,
                        "recipient_balance_before": 0.0, "recipient_balance_after": 0.0, "hour_of_day": 1}

    def tearDown(self):
        settings.API_KEY = self.original

    def test_missing_and_wrong_keys_are_rejected(self):
        self.assertEqual(self.client.post("/api/predict", json=self.payload).status_code, 401)
        self.assertEqual(self.client.post("/api/predict", json=self.payload,
                                          headers={"Authorization": "Bearer nope"}).status_code, 401)

    def test_prediction_reports_variant_threshold_and_persistence(self):
        response = self.client.post("/api/predict", json=self.payload, headers=self.headers)
        self.assertEqual(response.status_code, 200, response.text)
        body = response.json()
        self.assertEqual(body["model_variant"], "baseline")
        self.assertIn(body["prediction"], ("FRAUD", "LEGITIMATE"))
        self.assertIn("decision_threshold", body)
        self.assertIn("saved", body)
        explanation = body["explanation"]
        total = explanation["starting_risk_percent"] + sum(f["points"] for f in explanation["factors"])             + explanation["other_factors_points"]
        self.assertAlmostEqual(total, body["risk_percent"], delta=0.6)
        if not body["saved"]:
            self.assertIn("NOT saved", body["persistence_note"])

    def test_paysim_and_momtsim_formats_use_their_own_field_names(self):
        paysim = {"input_format": "paysim", "type": "TRANSFER", "amount": 181, "oldbalanceOrg": 181,
                  "newbalanceOrig": 0, "oldbalanceDest": 0, "newbalanceDest": 0, "nameDest_type": "Customer (C...)", "step": 1}
        body = self.client.post("/api/predict", json=paysim, headers=self.headers).json()
        self.assertEqual(body["prediction"], "FRAUD" if body["risk_percent"] >= body["threshold_percent"] else "LEGITIMATE")
        fields = " ".join(f["field"] for f in body["explanation"]["factors"])
        self.assertTrue(any(name in fields for name in ("oldbalanceOrg", "newbalanceOrig", "type")))
        momtsim = {"input_format": "momtsim", "transactionType": "PAYMENT", "amount": 598.97, "oldBalInitiator": 8.92,
                   "newBalInitiator": 8.92, "oldBalRecipient": 0, "newBalRecipient": 0, "recipient_type": "Merchant or agent", "step": 0}
        body = self.client.post("/api/predict", json=momtsim, headers=self.headers).json()
        self.assertEqual(body["input_format"], "momtsim")
        self.assertNotIn("oldbalanceOrg", " ".join(f["field"] for f in body["explanation"]["factors"]))
        bad = self.client.post("/api/predict", json={**momtsim, "transactionType": "CASH_IN"}, headers=self.headers)
        self.assertEqual(bad.status_code, 400)
        bad = self.client.post("/api/predict", json={**momtsim, "input_format": "other"}, headers=self.headers)
        self.assertEqual(bad.status_code, 400)

    def test_reweighted_variant_and_invalid_variant(self):
        variants = self.client.get("/api/schema", headers=self.headers).json()["variants"]
        if "reweighted" in variants:
            body = self.client.post("/api/predict", json={**self.payload, "model_variant": "reweighted"},
                                    headers=self.headers).json()
            self.assertEqual(body["model_variant"], "reweighted")
        bad = self.client.post("/api/predict", json={**self.payload, "model_variant": "other"}, headers=self.headers)
        self.assertEqual(bad.status_code, 400)

    def test_overdrawn_balances_are_accepted(self):
        overdrawn = {**self.payload, "source": "momtsim", "sender_balance_before": -5000.0, "sender_balance_after": -5181.0}
        response = self.client.post("/api/predict", json=overdrawn, headers=self.headers)
        self.assertEqual(response.status_code, 200, response.text)
        bad = self.client.post("/api/predict", json={**self.payload, "amount": -1}, headers=self.headers)
        self.assertEqual(bad.status_code, 400)

    def test_oversized_bodies_are_refused(self):
        big = {**self.payload, "padding": "x" * (settings.MAX_JSON_BYTES + 10)}
        self.assertEqual(self.client.post("/api/predict", json=big, headers=self.headers).status_code, 413)

        def chunks():  # no Content-Length: the limit must hold while reading
            yield b'{"padding": "'
            for _ in range(settings.MAX_JSON_BYTES // 1000 + 2):
                yield b"x" * 1000
            yield b'"}'
        response = self.client.post("/api/predict", content=chunks(), headers={**self.headers, "Content-Type": "application/json"})
        self.assertEqual(response.status_code, 413)

    def test_rate_limit_returns_429_with_retry_after(self):
        from app.auth import rate_limiter
        saved = settings.API_RATE_LIMIT_PER_MINUTE, settings.API_RATE_BURST
        try:
            settings.API_RATE_LIMIT_PER_MINUTE, settings.API_RATE_BURST = 6, 2
            rate_limiter._buckets.clear()
            codes = [self.client.get("/api/schema", headers=self.headers).status_code for _ in range(3)]
            self.assertEqual(codes, [200, 200, 429])
            last = self.client.get("/api/schema", headers=self.headers)
            self.assertIn("retry-after", {k.lower() for k in last.headers})
            self.assertEqual(self.client.get("/api/health").status_code, 200)  # health is never limited
        finally:
            settings.API_RATE_LIMIT_PER_MINUTE, settings.API_RATE_BURST = saved
            rate_limiter._buckets.clear()

    def test_schema_mismatch_and_invalid_values_are_rejected(self):
        bad = self.client.post("/api/predict", json={**self.payload, "amount": "inf"}, headers=self.headers)
        self.assertEqual(bad.status_code, 400)
        files = {"file": ("x.csv", b"foo,bar\n1,2\n", "text/csv")}
        self.assertEqual(self.client.post("/api/predict/batch", files=files, headers=self.headers).status_code, 400)


if __name__ == "__main__":
    unittest.main()
