import math
import unittest
from unittest.mock import patch

import demi
from demi_demo import FEATURE_A, FEATURE_B, NONCASES, OUTCOME, fit_synthetic_model, synthetic_edges


class StandaloneV24Test(unittest.TestCase):
    def test_385_cases_use_clustered_poisson(self):
        with patch("demi.sqlite3.connect", side_effect=AssertionError("unexpected database access")):
            model = fit_synthetic_model(385)
        present = {FEATURE_A: 1, FEATURE_B: 1}

        self.assertEqual(model["sample_type"], "small")
        self.assertEqual(model["probability_status"], "available")
        self.assertEqual(model["probability_method"], "small_sample_pooled_poisson_v1")
        self.assertEqual(model["temporal_order_source"], "not_required_net_count")
        self.assertEqual(model["predict_score"](present), 2)
        self.assertAlmostEqual(model["predict_proba"]({}), 385 / (385 + NONCASES))
        self.assertGreater(model["predict_proba"](present), model["predict_proba"]({}))

    def test_386_cases_use_stored_order_and_log_odds(self):
        with patch("demi.sqlite3.connect", side_effect=AssertionError("unexpected database access")):
            model = fit_synthetic_model(
                386, global_temporal_order={FEATURE_A: 0.75, FEATURE_B: 0.25}
            )
        present = {FEATURE_A: 1, FEATURE_B: 1}
        score = model["predict_score"](present)
        log_odds = model["prior_log_odds"] + score

        self.assertEqual(model["sample_type"], "large")
        self.assertEqual(model["probability_method"], "prior_log_odds_plus_score")
        self.assertEqual(model["score_predictors"], [FEATURE_A, FEATURE_B])
        self.assertAlmostEqual(model["predict_proba"](present), 1 / (1 + math.exp(-log_odds)))
        self.assertAlmostEqual(model["predict_proba"]({}), 386 / (386 + NONCASES))

    def test_large_target_without_order_has_actionable_error(self):
        with patch("demi.sqlite3.connect", side_effect=AssertionError("unexpected database access")):
            with self.assertRaisesRegex(demi.MissingGlobalTemporalOrderError, "global_temporal_order"):
                fit_synthetic_model(386)

    def test_missing_small_target_pairwise_source_keeps_score(self):
        model = demi.run_demi(
            synthetic_edges(385),
            force_outcome=OUTCOME,
            outcome_prior_counts=(385, NONCASES),
            small_sample_probability=True,
            temporal_order_db_path="",
        )
        present = {FEATURE_A: 1, FEATURE_B: 1}
        self.assertEqual(model["probability_status"], "unavailable")
        self.assertEqual(model["probability_failure_reason"], "pairwise_data_not_supplied")
        self.assertTrue(math.isnan(model["predict_proba"](present)))
        self.assertEqual(model["predict_score"](present), 2)


if __name__ == "__main__":
    unittest.main()
