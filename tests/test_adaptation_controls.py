"""Verify control isolation and common random draws in real short runs."""

import sys
from pathlib import Path

# Repository layout: make src/, experiments/ and analysis/ importable.
sys.path[:0] = [str(Path(__file__).resolve().parents[1] / d) for d in ("src", "experiments", "analysis")]

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from omrq_loop import CandidateAttacker, run_omrq
from run_adaptation_controls import CONDITIONS


class AdaptationControlTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        rng = np.random.default_rng(9)
        frame = pd.DataFrame(rng.integers(0, 2, (48, 6)), columns=[f"X{i}" for i in range(6)])
        frame.insert(0, "UUID", [str(i) for i in range(48)])
        frame.to_csv(self.root / "features.csv", index=False)
        pd.DataFrame({"uuid": frame.UUID.iloc[-8:]}).to_csv(self.root / "labels.csv", index=False)

    def run_control(self, attacker, condition):
        return run_omrq(
            T=3, k=5, batch_size=12, n_attacks=4,
            output_dir=self.root / f"{attacker}_{condition}", processes_csv=self.root / "features.csv",
            labels_csv=self.root / "labels.csv", attacker=attacker, ae_epochs=1,
            surrogate_epochs=2, neural_pretrain_epochs=2, neural_adapt_epochs=2,
            paired_random_streams=True, record_adaptation_diagnostics=True,
            payload_compression="gzip", if_n_jobs=1, **CONDITIONS[condition],
        )

    def test_neural_controls_share_draws_and_freeze_actual_state(self):
        for attacker in ("gan", "diffusion"):
            runs = {condition: self.run_control(attacker, condition) for condition in CONDITIONS}
            for column in ("generated_sha256", "background_sha256", "inspection_scores_sha256"):
                self.assertEqual(len({df.iloc[0][column] for df in runs.values()}), 1)
            for df in runs.values():
                np.testing.assert_array_equal(df.background_sha256, runs["full"].background_sha256)
            for condition in ("frozen_generator", "frozen_both"):
                df = runs[condition]
                np.testing.assert_array_equal(df.generator_parameter_hash_before, df.generator_parameter_hash_after)
                np.testing.assert_array_equal(df.generator_state_hash_before, df.generator_state_hash_after)
                self.assertEqual(df.generator_summary_used_sha256.nunique(), 1)
            np.testing.assert_array_equal(runs["frozen_generator"].generated_sha256, runs["frozen_both"].generated_sha256)
            for condition in ("frozen_weights", "frozen_both"):
                np.testing.assert_allclose(runs[condition][["w_ae", "w_if", "w_ocsvm", "w_rid"]], 0.25)
                self.assertFalse(runs[condition].defender_weight_update_applied.any())
            self.assertTrue((runs["full"].generator_parameter_hash_before != runs["full"].generator_parameter_hash_after).any())
            np.testing.assert_allclose(runs["no_similarity"].inspection_recall_at_k, runs["no_similarity"].post_feedback_recall_at_k)
            payload = pd.read_csv(self.root / f"{attacker}_full" / "payloads" / "round_001.csv.gz")
            self.assertEqual(payload.inspected.sum(), 5)
            cfg = json.loads((self.root / f"{attacker}_full" / "config.json").read_text())
            self.assertTrue(cfg["paired_random_streams"])

    def test_frozen_candidate_receives_neither_feedback_nor_surrogate(self):
        original_generate = CandidateAttacker.generate

        def check_generate(instance, n_attacks, surrogate=None, q=None):
            self.assertIsNone(surrogate)
            np.testing.assert_array_equal(q, np.zeros(6))
            return original_generate(instance, n_attacks, surrogate=surrogate, q=q)

        with patch.object(CandidateAttacker, "update_summary", side_effect=AssertionError("Frozen feedback")), \
             patch.object(CandidateAttacker, "adapt", side_effect=AssertionError("Frozen update")), \
             patch.object(CandidateAttacker, "generate", new=check_generate):
            generator = self.run_control("candidate", "frozen_generator")
            both = self.run_control("candidate", "frozen_both")
        np.testing.assert_array_equal(generator.generated_sha256, both.generated_sha256)


if __name__ == "__main__":
    unittest.main()
