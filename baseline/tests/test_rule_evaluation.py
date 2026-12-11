"""A checkpoint-free rule baseline must share PPO's scene and trace contracts."""

import hashlib
import json
import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml


class RuleEvaluationTests(unittest.TestCase):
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
        self.config["policy"] = {"type": "least_covered_nearest"}

    def evaluator(self):
        try:
            from scripts.evaluate_rule import evaluate_rule
        except ModuleNotFoundError as exc:
            if exc.name == "scripts.evaluate_rule":
                self.fail("The checkpoint-free rule evaluation entry point is missing.")
            raise
        return evaluate_rule

    def test_default_function_returns_two_means_without_a_checkpoint(self):
        scores = self.evaluator()(self.config, episodes=1)
        self.assertEqual(set(scores), {"acs", "fairness"})
        self.assertTrue(all(np.isfinite(value) and 0 <= value <= 1 for value in scores.values()))

    def test_cli_records_rule_identity_seeds_statistics_and_physical_trajectories(self):
        self.evaluator()  # Fail clearly for an absent feature before invoking the CLI.
        from envs.uav_coverage_env import make_env

        config_file = self.folder / "physical-test.yaml"
        config_file.write_text(yaml.safe_dump(self.config), encoding="utf-8")
        output = self.folder / "two-scenes"
        run = subprocess.run(
            [sys.executable, "-m", "scripts.evaluate_rule", "--config", str(config_file),
             "--seeds", "10003", "10007", "--output-dir", str(output)],
            capture_output=True, text=True,
        )
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        payload = json.loads((output / "evaluation.json").read_text(encoding="utf-8"))
        self.assertIsNone(payload["checkpoint"])
        self.assertIsNone(payload["training_config_from_checkpoint"])
        self.assertEqual(payload["policy"]["type"], "least_covered_nearest")
        self.assertIs(payload["policy"]["trainable"], False)
        self.assertIs(payload["policy"]["uses_neighbor_observations"], False)
        self.assertEqual(payload["evaluation"]["seeds"], [10003, 10007])
        self.assertEqual(payload["evaluation"]["action_mode"], "deterministic_rule")
        self.assertEqual(payload["evaluation_config"]["env"], self.config["env"])
        self.assertEqual([row["seed"] for row in payload["episodes"]], [10003, 10007])
        self.assertEqual(payload["summary"]["std_ddof"], 1)
        scores = np.array([[row["acs"], row["fairness"]] for row in payload["episodes"]])
        for index, name in enumerate(("acs", "fairness")):
            self.assertAlmostEqual(payload["summary"][name + "_mean"], scores[:, index].mean())
            self.assertAlmostEqual(payload["summary"][name + "_std"], scores[:, index].std(ddof=1))
        for name in ("policies/greedy.py", "scripts/evaluate_rule.py"):
            digest = hashlib.sha256(Path(name).read_bytes()).hexdigest()
            self.assertEqual(payload["provenance"]["source_sha256"][name], digest)

        # Hand-checked nearest grid centres at reset; every coverage rate is zero.
        first_targets = {10003: [[75, 75], [75, 25]], 10007: [[75, 25], [25, 75]]}
        for row in payload["episodes"]:
            trajectory = output / row["trajectory_file"]
            self.assertEqual(hashlib.sha256(trajectory.read_bytes()).hexdigest(), row["trajectory_sha256"])
            self.assertEqual(row["steps"], 3)
            env = make_env(self.config["env"])
            env.reset(seed=row["seed"])
            delta = np.array(first_targets[row["seed"]]) - env.uav_pos
            first_heading = np.arctan2(delta[:, 1], delta[:, 0])
            with np.load(trajectory, allow_pickle=False) as trace:
                self.assertEqual(trace["positions_m"].shape, (4, 2, 2))
                self.assertEqual(trace["communication_success"].shape, (3, 2, 4))
                np.testing.assert_array_equal(trace["positions_m"][0], env.uav_pos)
                np.testing.assert_allclose(trace["actions_m_s_rad"][0, :, 0], [1, 1])
                np.testing.assert_allclose(trace["actions_m_s_rad"][0, :, 1], first_heading, atol=1e-6)
                np.testing.assert_allclose(trace["normalized_actions"][..., 0], 1.0)
                np.testing.assert_allclose(
                    trace["normalized_actions"][..., 1], trace["actions_m_s_rad"][..., 1] / math.pi,
                    atol=1e-6,
                )
                for step in range(3):
                    info = env.step(trace["actions_m_s_rad"][step])[4]
                    np.testing.assert_array_equal(trace["positions_m"][step + 1], env.uav_pos)
                    np.testing.assert_array_equal(trace["energy_j"][step + 1], env.energy)
                    np.testing.assert_array_equal(
                        trace["communication_success"][step], info["communication_success"],
                    )
                self.assertAlmostEqual(row["acs"], info["acs"])
                self.assertAlmostEqual(row["fairness"], info["fairness"])

    def test_explicit_single_scene_overrides_episode_count_and_has_no_sample_std(self):
        output = self.folder / "one-scene"
        self.evaluator()(self.config, episodes=9, seeds=[10003], output_dir=str(output))
        payload = json.loads((output / "evaluation.json").read_text(encoding="utf-8"))
        self.assertEqual(payload["summary"]["episode_count"], 1)
        self.assertIsNone(payload["summary"]["acs_std"])
        self.assertIsNone(payload["summary"]["fairness_std"])

    def test_invalid_seeds_and_existing_results_are_not_accepted(self):
        evaluate = self.evaluator()
        for seeds in ([], [10003, 10003], [-1], [True]):
            with self.subTest(seeds=seeds), self.assertRaises(ValueError):
                evaluate(self.config, seeds=seeds)
        output = self.folder / "previous-results"
        output.mkdir()
        sentinel = output / "evaluation.json"
        sentinel.write_text('{"preserve": true}', encoding="utf-8")
        with self.assertRaises(FileExistsError):
            evaluate(self.config, seeds=[10003], output_dir=str(output))
        self.assertEqual(sentinel.read_text(encoding="utf-8"), '{"preserve": true}')


if __name__ == "__main__":
    unittest.main()
