"""Pairing, diagnosis timing and constrained shifts in the final mechanics tables."""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools"))
from mechanics_extension import MECHANICS, compare_models, paired_observations
from test_primary_results import fixture


def synthetic_visits():
    frame = pd.DataFrame(
        {
            "child_index": [1, 2, 3],
            "test_date": pd.to_datetime(["2018-01-01"] * 3),
            "visit_label": ["24 months"] * 3,
            "tb_first_dx": pd.to_datetime([None, "2018-01-01", "2018-01-02"]),
            "post_any": [0, 1, 0],
            "y_std": [0.0, 1.0, 2.0],
        }
    )
    frame["date_of_test_ilf2"] = frame.test_date
    frames = {}
    for measure in MECHANICS:
        sign = -1 if measure in ("ree", "resistance") else 1
        frames[measure] = frame.assign(outcome_value=sign * frame.y_std, **{measure: frame.y_std})
    return {"frames": frames}


class MechanicsExtensionTests(unittest.TestCase):
    def test_same_day_as_diagnosis_excluded_missing_pair_retained(self):
        sample = synthetic_visits()
        sample["frames"]["xee"] = sample["frames"]["xee"].iloc[1:]
        observed = paired_observations(sample).set_index("child_index")
        self.assertEqual(set(observed.index), {1, 3})
        self.assertTrue(pd.isna(observed.loc[1, "xee"]))
        self.assertEqual(observed.loc[3, "xee"], 2.0)

    def test_split_measurement_dates_do_not_count_as_pairs(self):
        sample = synthetic_visits()
        sample["frames"]["ree"].loc[0, ["test_date", "date_of_test_ilf2"]] = pd.Timestamp("2018-01-02")
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            paired_observations(sample)

    def test_departures_use_distinct_children_and_are_separate_from_ratio(self):
        primary, contract = fixture()
        contrasts = np.zeros((2, 4, 3, 3))
        contrasts[..., 0, 1] = np.sqrt(2)
        deviations = np.zeros((2, 4, 4, 3))
        deviations[..., 0, 1] = 1.0
        deviations[..., 1, 1] = -1.0
        specific = dict(primary, measure_deviation_contrasts=contrasts, measure_deviations=deviations)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp)
            compare_models(contract, primary, specific, output)
            results = pd.read_csv(output / "S14_departure_differences.csv")
            # Only one of three exposed children was diagnosed in infancy.
            self.assertAlmostEqual(results.iloc[0]["mean"], 2 / 3)
            ratios = pd.read_csv(output / "Table_S14.tsv", sep="\t")
            self.assertEqual(ratios.iloc[0, 2], ratios.iloc[0, 3])
            deviations[..., 0, 1] = 0.0
            with self.assertRaisesRegex(ValueError, "Helmert"):
                compare_models(contract, primary, specific, output)
