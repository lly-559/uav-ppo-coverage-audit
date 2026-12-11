"""Statistical and trajectory contracts for the formal experiment summary."""

import copy
import math
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scripts import summarize_experiments as analysis


class ExperimentSummaryTests(unittest.TestCase):
    def evaluations(self):
        # Model means are 0.2, 0.4, 0.6, whose sample SD is 0.2.
        return [
            {"training_seed": seed, "episodes": [
                {"seed": 10000, "acs": low, "fairness": low},
                {"seed": 10001, "acs": high, "fairness": high},
            ]}
            for seed, low, high in ((42, 0.1, 0.3), (142, 0.3, 0.5), (242, 0.5, 0.7))
        ]

    def test_dispersion_uses_model_means_instead_of_pooled_scenes(self):
        result = analysis.aggregate_scores(self.evaluations(), [42, 142, 242], [10000, 10001])
        self.assertAlmostEqual(result["acs_mean"], 0.4)
        self.assertAlmostEqual(result["acs_std_across_training_seeds"], 0.2)
        self.assertEqual(result["training_seed_count"], 3)

    def test_missing_or_duplicate_training_seed_is_rejected(self):
        cases = [self.evaluations()[:2], self.evaluations() + [self.evaluations()[0]]]
        for rows in cases:
            with self.subTest(count=len(rows)), self.assertRaises(ValueError):
                analysis.aggregate_scores(rows, [42, 142, 242], [10000, 10001])

    def test_different_or_duplicate_scene_seed_is_rejected(self):
        for replacement in (99999, 10000):
            rows = self.evaluations()
            rows[1]["episodes"][1]["seed"] = replacement
            with self.subTest(seed=replacement), self.assertRaises(ValueError):
                analysis.aggregate_scores(rows, [42, 142, 242], [10000, 10001])

    def test_duplicate_declared_scene_seed_cannot_inflate_scene_count(self):
        with self.assertRaises(ValueError):
            analysis.aggregate_scores(self.evaluations(), [42, 142, 242], [10000, 10001, 10001])

    def test_rule_scene_dispersion_is_not_training_seed_dispersion(self):
        result = analysis.aggregate_rule([
            {"seed": 10000, "acs": 0.1, "fairness": 0.1},
            {"seed": 10001, "acs": 0.9, "fairness": 0.9},
        ], [10000, 10001])
        self.assertAlmostEqual(result["acs_mean"], 0.5)
        self.assertAlmostEqual(result["acs_std_across_evaluation_scenes"], math.sqrt(0.32))
        self.assertIsNone(result["acs_std_across_training_seeds"])
        self.assertIsNone(result["training_seed_count"])

    def trace(self):
        return {
            "positions_m": np.array([[[5., 5.], [6., 5.]], [[10., 5.], [6., 5.]], [[10., 5.], [6., 5.]]]),
            "energy_j": np.array([[100., 100.], [90., 90.], [80., 80.]]),
            "coverage_count": np.array([[0., 0.], [1., 0.], [2., 1.]]),
            "physical_coverage": np.ones((2, 2, 2), dtype=bool),
            "communication_success": np.array([[[True, False], [False, False]], [[True, True], [False, False]]]),
        }

    def test_boundary_stalling_and_coverage_are_measured_from_trace(self):
        result = analysis.trajectory_diagnostics(self.trace(), map_size=10.)
        self.assertEqual(result["ever_successfully_served_pois"], 2)
        self.assertEqual(result["boundary_fraction_of_uav_steps"], 0.5)
        self.assertEqual(result["stationary_fraction_of_uav_steps"], 0.75)
        self.assertEqual(result["failed_fraction_of_physical_links"], 0.625)
        self.assertEqual(result["min_remaining_energy_j"], 80.)
        self.assertFalse(result["any_uav_depleted"])

    def test_inconsistent_success_and_coverage_counts_are_rejected(self):
        z = self.trace()
        z["coverage_count"][-1, 1] = 0
        with self.assertRaises(ValueError):
            analysis.trajectory_diagnostics(z, map_size=10.)

    def test_median_checkpoint_is_selected_without_using_best_score(self):
        rows = [{"training_seed": 42, "acs_mean": 0.9},
                {"training_seed": 142, "acs_mean": 0.2},
                {"training_seed": 242, "acs_mean": 0.4}]
        self.assertEqual(analysis.representative_training_seed(rows), 242)
        tied = copy.deepcopy(rows)
        for row in tied:
            row["acs_mean"] = 0.5
        self.assertEqual(analysis.representative_training_seed(tied), 142)

    def matched_records(self):
        config = {"seed": 42, "env": {"max_steps": 2, "map_size": 10., "uav_num": 2},
                  "model": {"emb_dim": 8, "extractor": "mean", "use_neighbors": True},
                  "agent": {"gamma": 0.99}, "train": {"episodes": 2, "checkpoint": "model.pt"}}
        provenance = {"git": {"commit": "frozen", "dirty": False, "status": ""},
                      "source_sha256": {"env.py": "digest"}, "versions": {"torch_num_threads": 1}}
        train = {"status": "completed", "effective_config": config, "provenance": provenance,
                 "training": {"episodes": 2, "master_seed": 42, "environment_seeds": [42, 43],
                              "initialization": "random", "action_mode": "sampled", "device": "cpu"}}
        evaluation = {"evaluation_config": copy.deepcopy(config), "training_config_from_checkpoint": copy.deepcopy(config),
                      "provenance": copy.deepcopy(provenance),
                      "evaluation": {"seeds": [10000, 10001], "device": "cpu", "action_mode": "deterministic", "max_steps": 2}}
        rule = {"evaluation_config": {"env": copy.deepcopy(config["env"])}, "provenance": copy.deepcopy(provenance),
                "evaluation": {"seeds": [10000, 10001], "device": "cpu", "action_mode": "deterministic_rule", "max_steps": 2}}
        return [(train, evaluation), copy.deepcopy((train, evaluation))], rule

    def test_mixed_environment_or_training_budget_is_rejected(self):
        for section, key, value in (("env", "map_size", 20.), ("train", "episodes", 3)):
            records, rule = self.matched_records()
            records[1][0]["effective_config"][section][key] = value
            records[1][1]["evaluation_config"][section][key] = value
            records[1][1]["training_config_from_checkpoint"][section][key] = value
            with self.subTest(section=section), self.assertRaises(ValueError):
                analysis.check_comparability(records, rule, expected_commit="frozen")

    def test_mixed_commit_or_source_hash_is_rejected(self):
        for field in ("git", "source_sha256"):
            records, rule = self.matched_records()
            if field == "git":
                rule["provenance"][field]["commit"] = "different"
            else:
                records[1][0]["provenance"][field]["env.py"] = "changed"
            with self.subTest(field=field), self.assertRaises(ValueError):
                analysis.check_comparability(records, rule, expected_commit="frozen")

    def test_comparison_accepts_extractor_and_neighbor_ablation_with_same_budget(self):
        records, rule = self.matched_records()
        train, evaluation = records[1]
        train["effective_config"]["seed"] = 142
        train["effective_config"]["model"] = {"emb_dim": 8, "extractor": "attention", "use_neighbors": False}
        train["training"].update({"master_seed": 142, "environment_seeds": [142, 143]})
        evaluation["evaluation_config"] = copy.deepcopy(train["effective_config"])
        evaluation["training_config_from_checkpoint"] = copy.deepcopy(train["effective_config"])
        result = analysis.check_comparability(records, rule, expected_commit="frozen")
        self.assertEqual(result["env"]["map_size"], 10.)
        self.assertEqual(result["train"]["episodes"], 2)

    def test_summary_output_preserves_existing_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            sentinel = Path(folder) / "keep.json"
            sentinel.write_text("original", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                analysis.write_outputs({}, Path(folder))
            self.assertEqual(sentinel.read_text(encoding="utf-8"), "original")

    def test_summary_and_csv_are_exported_without_losing_precision(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / "new"
            bundle = {"summary": {"acs_mean": 0.1234567890123456, "cases": []},
                      "group_scores": [{"group": "mean", "acs_mean": 0.1234567890123456}],
                      "checkpoint_scores": [], "evaluation_scenes": [], "training_curves": [], "trajectory_diagnostics": []}
            analysis.write_outputs(bundle, output)
            payload = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(payload["acs_mean"], 0.1234567890123456)
            self.assertIn("0.1234567890123456", (output / "group_scores.csv").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
