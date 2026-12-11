"""Evaluation records preserve scene identity, dispersion and physical traces.

A constant actor is only a test fixture for predictable motion, not a
training initialization or an expert policy used by reproduction experiments.
"""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml

from agents import PPOAgent
from envs.uav_coverage_env import make_env
from scripts.evaluate import evaluate


class EvaluationRecordTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name)
        with open("configs/physical_mean.yaml", encoding="utf-8") as handle:
            self.config = yaml.safe_load(handle)
        self.config["env"].update(
            uav_num=2, grid_size=2, map_size=100.0, max_steps=3,
            max_speed=1.0, cover_range=30.0, comm_range=1000.0,
        )
        self.config["model"]["emb_dim"] = 8
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(2026)
            agent = PPOAgent(emb_dim=8, extractor_type="mean")
        with torch.no_grad():
            agent.actor.weight.zero_()
            agent.actor.bias.zero_()
        self.checkpoint = self.folder / "constant-test-actor.pt"
        torch.save({"state_dict": agent.state_dict(), "config": self.config}, self.checkpoint)

    def test_default_call_keeps_original_two_metric_return_contract(self):
        scores = evaluate(self.config, str(self.checkpoint), episodes=1)
        self.assertEqual(set(scores), {"acs", "fairness"})
        self.assertTrue(all(np.isfinite(value) for value in scores.values()))

    def test_requested_seeds_and_sample_dispersion_are_saved(self):
        output = self.folder / "two-scenes"
        scores = evaluate(
            self.config, str(self.checkpoint),
            seeds=[10003, 10007], output_dir=str(output),
        )
        payload = json.loads((output / "evaluation.json").read_text(encoding="utf-8"))
        self.assertEqual(payload["evaluation"]["seeds"], [10003, 10007])
        self.assertEqual(payload["evaluation"]["action_mode"], "deterministic")
        self.assertEqual([row["seed"] for row in payload["episodes"]], [10003, 10007])
        # Three slots cover respectively [0,3,0,3] and [0,3,0,2] times.
        expected_acs = [0.5, 5.0 / 12.0]
        for row, expected in zip(payload["episodes"], expected_acs):
            self.assertAlmostEqual(row["acs"], expected, places=6)
            self.assertEqual(row["steps"], 3)
        summary = payload["summary"]
        self.assertEqual(summary["episode_count"], 2)
        self.assertEqual(summary["std_ddof"], 1)
        self.assertAlmostEqual(summary["acs_mean"], np.mean(expected_acs), places=6)
        self.assertAlmostEqual(summary["acs_std"], np.std(expected_acs, ddof=1), places=6)
        self.assertEqual(summary["acs_mean"], scores["acs"])
        self.assertEqual(summary["fairness_mean"], scores["fairness"])
        self.assertAlmostEqual(
            summary["fairness_std"],
            np.std([row["fairness"] for row in payload["episodes"]], ddof=1),
        )

    def test_physical_trajectory_matches_scene_seed_actions_and_metrics(self):
        output = self.folder / "trajectory"
        evaluate(
            self.config, str(self.checkpoint),
            seeds=[10019], output_dir=str(output),
        )
        payload = json.loads((output / "evaluation.json").read_text(encoding="utf-8"))
        row = payload["episodes"][0]
        trajectory = output / row["trajectory_file"]
        self.assertTrue(trajectory.is_file())
        self.assertTrue(trajectory.resolve().is_relative_to(output.resolve()))
        env = make_env(self.config["env"])
        env.reset(seed=10019)
        with np.load(trajectory, allow_pickle=False) as trace:
            self.assertEqual(trace["positions_m"].shape, (4, 2, 2))
            self.assertEqual(trace["energy_j"].shape, (4, 2))
            self.assertEqual(trace["normalized_actions"].shape, (3, 2, 2))
            self.assertEqual(trace["actions_m_s_rad"].shape, (3, 2, 2))
            self.assertEqual(trace["coverage_count"].shape, (4, 4))
            self.assertEqual(trace["communication_success"].shape, (3, 2, 4))
            self.assertEqual(trace["physical_coverage"].shape, (3, 2, 4))
            self.assertEqual(trace["link_rate_bps"].shape, (3, 2, 4))
            self.assertEqual(trace["link_delay_seconds"].shape, (3, 2, 4))
            np.testing.assert_array_equal(trace["positions_m"][0], env.uav_pos)
            np.testing.assert_array_equal(trace["normalized_actions"], np.zeros((3, 2, 2)))
            np.testing.assert_allclose(trace["actions_m_s_rad"][..., 0], 0.5)
            np.testing.assert_allclose(trace["actions_m_s_rad"][..., 1], 0.0)
            np.testing.assert_array_equal(trace["coverage_count"][0], np.zeros(4))
            np.testing.assert_array_equal(trace["coverage_count"][-1], [1, 1, 0, 2])
            np.testing.assert_array_equal(
                trace["coverage_count"][1:],
                np.cumsum(trace["communication_success"].any(axis=1), axis=0),
            )
            self.assertTrue(np.all(trace["communication_success"] <= trace["physical_coverage"]))
            self.assertTrue(np.all(np.diff(trace["energy_j"], axis=0) <= 0))
            rates = trace["coverage_count"][-1] / row["steps"]
            self.assertAlmostEqual(row["acs"], float(rates.mean()))
            jain = float(rates.sum() ** 2 / (4 * np.square(rates).sum()))
            self.assertAlmostEqual(row["fairness"], jain)
        self.assertEqual(row["steps"], 3)
        self.assertFalse(row["terminated"])
        self.assertTrue(row["truncated"])

    def test_single_scene_does_not_claim_zero_uncertainty(self):
        output = self.folder / "one-scene"
        evaluate(
            self.config, str(self.checkpoint),
            seeds=[10003], output_dir=str(output),
        )
        payload = json.loads((output / "evaluation.json").read_text(encoding="utf-8"))
        self.assertIsNone(payload["summary"]["acs_std"])
        self.assertIsNone(payload["summary"]["fairness_std"])
        self.assertEqual(payload["summary"]["episode_count"], 1)

    def test_invalid_or_duplicate_scene_seeds_are_rejected(self):
        for seeds in ([], [10003, 10003], [-1], [3.5], [True]):
            with self.subTest(seeds=seeds), self.assertRaises(ValueError):
                evaluate(self.config, str(self.checkpoint), seeds=seeds)

    def test_existing_output_directory_is_not_overwritten(self):
        output = self.folder / "previous-results"
        output.mkdir()
        sentinel = output / "evaluation.json"
        sentinel.write_text('{"preserve": true}', encoding="utf-8")
        with self.assertRaises(FileExistsError):
            evaluate(
                self.config, str(self.checkpoint),
                seeds=[10003], output_dir=str(output),
            )
        self.assertEqual(sentinel.read_text(encoding="utf-8"), '{"preserve": true}')


if __name__ == "__main__":
    unittest.main()
