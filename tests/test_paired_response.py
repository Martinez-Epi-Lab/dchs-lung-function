"""Check paired bronchodilator response calculations."""

from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import paired_response as bdr


class PairedResponseTests(unittest.TestCase):
    def test_identical_pair_eligibility_and_negative_changes(self):
        p = pd.DataFrame(
            {
                "fev1": [2, 2, 0, 1, 2, 1],
                "fev1_post": [1, 3, 2, 0, 3, 2],
                "fev1_gli_pred": [4, 2, 4, 4, np.nan, np.inf],
            }
        )
        baseline, predicted = bdr.responses(p, "fev1")
        np.testing.assert_allclose(baseline, [-50, 50, np.nan, np.nan, np.nan, np.nan])
        np.testing.assert_allclose(predicted, [-25, 50, np.nan, np.nan, np.nan, np.nan])

    def test_threshold_boundaries(self):
        f = pd.DataFrame({"outcome_value": [-1, 10, 10.1, 11.99, 12]})
        for key in ("baseline_ge12", "predicted_ge12"):
            np.testing.assert_array_equal(bdr.positive(f, key), [0, 0, 0, 0, 1])
        np.testing.assert_array_equal(bdr.positive(f, "predicted_gt10"), [0, 0, 1, 1, 1])

    def test_standardization_on_probability_scale_with_distinct_child_weights(self):
        f = pd.DataFrame(
            {
                "child_index": [0, 0, 0, 1, 2],
                "post_infancy": [1, 1, 1, 0, 0],
                "post_age1_before5": [0, 0, 0, 1, 1],
            }
        )
        w = bdr.early_weight(f)
        self.assertAlmostEqual(w, 1 / 3)
        design = np.array([[1.0, 0.0], [1.0, 1.0]])
        draws = dict(
            intercept=np.array([[-2.0]]),
            beta=np.array([[[1.0]]]),
            loading_response=np.zeros((1, 1)),
            response_sd=np.zeros((1, 1)),
            total_infancy=np.array([[3.0]]),
            total_1to5=np.array([[-1.0]]),
            total_late=np.array([[0.0]]),
        )
        rr = bdr.standardize(draws, design, w)
        ref = expit([-2, -1]).mean()
        expected = (expit([1, 2]).mean() + 2 * expit([-3, -2]).mean()) / (3 * ref)
        self.assertAlmostEqual(rr["lt5"][0], expected)
        self.assertAlmostEqual(rr["late"][0], 1.0)

    def test_integration_over_both_random_effects(self):
        from scipy.integrate import quad
        from scipy.stats import norm

        draws = dict(
            intercept=np.array([[-1.0]]),
            beta=np.array([[[0.0]]]),
            loading_response=np.array([[-0.6]]),
            response_sd=np.array([[0.8]]),
            total_infancy=np.array([[1.0]]),
            total_1to5=np.array([[1.0]]),
            total_late=np.array([[1.0]]),
        )
        rr = bdr.standardize(draws, np.array([[1.0, 0.0]]), 0.5)
        ref, _ = quad(lambda x: expit(x - 1) * norm.pdf(x), -10, 10)
        self.assertAlmostEqual(rr["lt5"][0], 0.5 / ref, places=10)
