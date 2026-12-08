"""Regression tests for budget accounting, metric recovery, and shared scoring."""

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

from omrq_evaluation import RANKING_KEYS, evaluation_stages, ranking_metrics
from omrq_loop import EnsembleDefender, Oracle, run_omrq


class EvaluationTests(unittest.TestCase):
    def test_feedback_promotions_are_not_inspected_detections(self):
        y = np.array([0, 0, 1, 1])
        base = ranking_metrics(y, y, np.array([0.9, 0.1, 0.8, 0.7]), 2)
        post = ranking_metrics(y, y, np.array([0.9, 0.1, 1.0, 1.1]), 2)
        self.assertEqual(base["top_k_tp"], 1)
        self.assertEqual(post["top_k_tp"], 2)
        legacy = pd.DataFrame([{
            **post, "k": 2, "payload_size": 4, "total_positives": 2,
            "total_generated_attacks": 2, "confirmed_tp_feedback": 1, "unrealism": 0.1,
        }])
        recovered = evaluation_stages(legacy)
        pd.testing.assert_frame_equal(legacy, recovered[legacy.columns])
        self.assertEqual(recovered.loc[0, "inspection_recall_at_k"], 0.5)
        self.assertEqual(recovered.loc[0, "post_feedback_recall_at_k"], 1.0)
        self.assertEqual(recovered.loc[0, "inspection_fpr_at_k"], 0.5)
        self.assertTrue(pd.isna(recovered.loc[0, "inspection_ndcg_at_k"]))
        self.assertTrue(pd.isna(recovered.loc[0, "inspection_defender_utility"]))
        pd.testing.assert_frame_equal(recovered, evaluation_stages(recovered))

    def test_singleton_classes_preserve_differences_without_rescoring(self):
        defender = EnsembleDefender(2, reg_lambda=0)
        defender.names = ("a", "b")
        defender.weights = np.array([0.5, 0.5])
        with patch.object(defender, "component_scores", side_effect=AssertionError("Must reuse payload scores")):
            loss = defender.update_pairwise(np.array([[0.9, 0.2], [0.1, 0.8]]), np.array([1, 0]))
        self.assertAlmostEqual(loss, np.logaddexp(0.0, -0.1))
        self.assertGreater(defender.weights[0], defender.weights[1])
        self.assertAlmostEqual(defender.weights.sum(), 1.0)
        self.assertTrue((defender.weights >= 0).all())

    def test_missing_class_and_constant_components_are_safe(self):
        defender = EnsembleDefender(4)
        original = defender.weights.copy()
        self.assertEqual(defender.update_pairwise(np.zeros((2, 4)), np.ones(2)), 0.0)
        np.testing.assert_array_equal(original, defender.weights)
        loss = defender.update_pairwise(np.zeros((2, 4)), np.array([1, 0]))
        self.assertAlmostEqual(loss, np.log(2))
        np.testing.assert_allclose(original, defender.weights)

    def test_budget_ceiling_and_no_positives(self):
        y = np.array([0, 1, 1])
        metrics = ranking_metrics(y, y, np.array([0.0, 1.0, 2.0]), 9)
        self.assertEqual(metrics["top_k_tp"] + metrics["top_k_fp"], 3)
        metrics = ranking_metrics(np.zeros(3), np.zeros(3), np.arange(3), 2)
        self.assertEqual(metrics["recall_at_k"], 0)
        self.assertEqual(metrics["ndcg_at_k"], 0)
        self.assertAlmostEqual(metrics["fpr_at_k"], 2 / 3)

    def test_saved_payloads_reproduce_both_stages_with_one_query_per_round(self):
        torch.set_num_threads(1)
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            rng = np.random.default_rng(5)
            features = pd.DataFrame(rng.integers(0, 2, size=(48, 6)), columns=[f"X{i}" for i in range(6)])
            features.insert(0, "UUID", [str(i) for i in range(48)])
            features.to_csv(root / "features.csv", index=False)
            pd.DataFrame({"uuid": features["UUID"].iloc[-8:]}).to_csv(root / "labels.csv", index=False)
            reveal = Oracle.reveal
            with patch.object(Oracle, "reveal", autospec=True, side_effect=reveal) as query:
                rows = run_omrq(
                    T=2, k=5, batch_size=12, n_attacks=4, output_dir=root / "run",
                    processes_csv=root / "features.csv", labels_csv=root / "labels.csv",
                    attacker="gan", ae_epochs=1, surrogate_epochs=2,
                    neural_pretrain_epochs=2, neural_adapt_epochs=2,
                )
            self.assertEqual(query.call_count, 2)
            for _, row in rows.iterrows():
                payload = pd.read_csv(root / "run" / "payloads" / f"round_{int(row['round']):03d}.csv")
                self.assertEqual(int(payload["inspected"].sum()), 5)
                self.assertEqual(int(payload.loc[payload["inspected"], "label"].sum()), row["inspection_top_k_tp"])
                components = payload[[f"component_score_{n}" for n in EnsembleDefender.all_names]].to_numpy()
                weights = row[[f"scoring_w_{n}" for n in EnsembleDefender.all_names]].to_numpy(dtype=float)
                np.testing.assert_allclose(components @ weights, payload["base_score"], atol=1e-12)
                for stage, column in (("inspection", "base_score"), ("post_feedback", "post_feedback_score")):
                    calculated = ranking_metrics(payload["label"], payload["source_generated"], payload[column], 5, row["unrealism"])
                    for key in RANKING_KEYS:
                        self.assertAlmostEqual(row[f"{stage}_{key}"], calculated[key])
                        if stage == "post_feedback":
                            self.assertEqual(row[key], row[f"post_feedback_{key}"])
            config = json.loads((root / "run" / "config.json").read_text())
            self.assertEqual(config["oracle_queries_per_round"], 1)
            self.assertEqual(config["pairwise_normalization"], "payload_shared_minmax")
            with self.assertRaises(FileExistsError):
                run_omrq(output_dir=root / "run")


if __name__ == "__main__":
    unittest.main()
