"""Check posterior summaries and the tables included in the manuscript."""

from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from final_manuscript import revised_table
from manuscript_s1 import SUMMARIES, manuscript_rows
from dchs_lung_function.analysis.sensitivities import attenuation
from predictive_checks import components, sample_scores


class ManuscriptTests(unittest.TestCase):
    def test_manuscript_attenuation(self):
        rows = list(manuscript_rows())[2:]
        self.assertEqual([r[2::2] for r in rows], [
            ["—", "—"], ["4.6%", "3.7%"], ["0.9%", "1.1%"],
            ["7.6%", "7.4%"], ["12.5%", "11.2%"],
        ])
        for summary, row in zip(SUMMARIES[1:], rows[1:], strict=True):
            for column in (1, 2):
                value, _ = attenuation(summary[column][0], SUMMARIES[0][column][0])
                self.assertEqual(row[2 * column], f"{value:.1f}%")

    def test_correlated_components_are_summed_before_interval(self):
        sample = {"weights": [1, 3, 8], "audit": {"outcomes": {"target": {"scale": 2.0}}}}
        draws = dict(
            loading_ratio_mechanics=np.ones(3),
            shift_mechanics=np.array([-1.0, 0.0, 1.0]),
            shift_mechanics_infancy=np.full(3, 4.0),
            direct_ratio=np.array([1.0, 0.0, -1.0]),
            direct_ratio_infancy=np.zeros(3),
            assoc_mechanics=np.log([1.0, 2.0, 9.0]),
        )
        result = components(sample, draws).set_index("term")
        np.testing.assert_allclose(result.loc["total", ["estimate", "lower", "upper"]], 2.0)
        self.assertEqual(result.at["tb_rate_ratio_per_sd", "estimate"], 2.0)

    def test_no_hazard_association_recovers_normal_conditional(self):
        p = np.array([1.0, 4.0, 9.0])
        b = np.array([1.0, 2.0, -1.0])
        actual = sample_scores(p, b, np.ones(3), 0.0, np.random.default_rng(2))
        expected = b / p + np.random.default_rng(2).normal(size=3) / np.sqrt(p)
        np.testing.assert_allclose(actual, expected)

    def test_s6_keeps_later_ages_and_any_tb(self):
        headings = [
            "Measure",
            "TB <1 year",
            "TB 1 to <5 years",
            "TB ≥5 years",
            "TB <5 years*",
            "Any recorded TB*",
        ]
        rows = [headings] + [[str(i), "infant", "one", "five", "early", "any"] for i in range(6)]
        self.assertEqual(revised_table("appendix_table_s6_post", rows)[1], ["0", "one", "five", "any"])
        with self.assertRaises(ValueError):
            revised_table("appendix_table_s6_pre", rows[:-1])
