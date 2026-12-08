"""Seed-level inference must preserve pairing and reject missing controls."""

import sys
from pathlib import Path

# Repository layout: make src/, experiments/ and analysis/ importable.
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("src", "experiments", "analysis")]

import unittest

import numpy as np
import pandas as pd

from analyze_adaptation_controls import CONDITIONS, METRICS, mean_interval, paired_contrasts


class AdaptationStatisticsTests(unittest.TestCase):
    def fixture(self):
        records = []
        for seed in range(5):
            for condition in CONDITIONS:
                offset = {"full": 0.1, "frozen_generator": 0.05, "frozen_weights": 0.02,
                          "frozen_both": 0.0, "no_similarity": 0.08}[condition]
                row = {"dataset": "test", "attacker": "test", "window": "all", "seed": seed,
                       "condition": condition, "rounds": 30}
                row.update({metric: seed / 10 + offset for metric in METRICS})
                records.append(row)
        return pd.DataFrame(records)

    def test_pairing_cancels_seed_baselines_and_uses_five_replications(self):
        effects, differences = paired_contrasts(self.fixture(), list(range(5)))
        row = effects[(effects.contrast == "weights_with_fixed_generator") & (effects.metric == "inspection_recall_at_k")].iloc[0]
        self.assertEqual(row.n_seeds, 5)
        self.assertAlmostEqual(row.estimate, 0.05)
        self.assertAlmostEqual(row.ci_low, 0.05)
        self.assertAlmostEqual(row.ci_high, 0.05)
        self.assertEqual(len(differences[(differences.contrast == "weights_with_fixed_generator") & (differences.metric == "inspection_recall_at_k")]), 5)
        interaction = effects[(effects.contrast == "generator_weight_interaction") & (effects.metric == "inspection_recall_at_k")].iloc[0]
        self.assertAlmostEqual(interaction.estimate, 0.03)

    def test_missing_seed_or_condition_is_rejected(self):
        frame = self.fixture().iloc[:-1]
        with self.assertRaises(ValueError):
            paired_contrasts(frame, list(range(5)))

    def test_interval_uses_student_t_across_seed_values(self):
        mean, low, high = mean_interval([0, 1, 2, 3, 4])
        self.assertEqual(mean, 2)
        self.assertAlmostEqual(high - mean, 1.9632431615, places=8)
        self.assertAlmostEqual(mean - low, high - mean)
        with self.assertRaises(ValueError):
            mean_interval([0, np.nan])


if __name__ == "__main__":
    unittest.main()
