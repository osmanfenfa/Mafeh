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
from app.models.train import best_f1_threshold, decision_metrics, finalize
from app.utils import (
    FEATURE_SETS, POOLED_SCHEMA, POST_TXN_NUMERIC, SIM_DEMOGRAPHIC_COLUMNS, account_token,
    build_pipeline, engineer_features, harmonize_raw,
)
from scripts.build_pooled_dataset import assign_splits, simulate_demographics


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
        pre = set(FEATURE_SETS["pre_authorisation"].columns)
        self.assertFalse(pre & set(POST_TXN_NUMERIC))
        self.assertTrue(set(POST_TXN_NUMERIC) <= set(FEATURE_SETS["post_transaction"].columns))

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


class ModelAndExplanationTests(unittest.TestCase):
    def test_isolation_forest_scores_are_bounded(self):
        X = np.random.default_rng(0).normal(size=(200, 3))
        scores = IsolationForestScorer(n_estimators=20, random_state=0).fit(X).predict_proba(X)[:, 1]
        self.assertTrue(((scores >= 0) & (scores <= 1)).all())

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

    def test_schema_mismatch_and_invalid_values_are_rejected(self):
        bad = self.client.post("/api/predict", json={**self.payload, "amount": "inf"}, headers=self.headers)
        self.assertEqual(bad.status_code, 400)
        files = {"file": ("x.csv", b"foo,bar\n1,2\n", "text/csv")}
        self.assertEqual(self.client.post("/api/predict/batch", files=files, headers=self.headers).status_code, 400)


if __name__ == "__main__":
    unittest.main()
