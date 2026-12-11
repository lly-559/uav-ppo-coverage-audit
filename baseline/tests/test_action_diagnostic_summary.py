"""Hand-calculated contracts for nested, paired action-mode diagnostics."""
import copy
import importlib
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np


class ActionDiagnosticSummaryTests(unittest.TestCase):
    def api(self):
        # An explicit missing-feature assertion gives a readable RED result.
        spec = importlib.util.find_spec("scripts.summarize_action_diagnostics")
        self.assertIsNotNone(spec, "The action-diagnostic summarizer is not implemented")
        return importlib.import_module("scripts.summarize_action_diagnostics")

    def models(self):
        rows = []
        for seed, det, sampled in ((42, .1, .3), (142, .2, .5), (242, .3, .7)):
            def episodes(mean, offset):
                return [{"seed": 10000, "acs": mean - offset, "fairness": mean - offset},
                        {"seed": 10001, "acs": mean + offset, "fairness": mean + offset}]
            rows.append({"training_seed": seed, "deterministic": {"episodes": episodes(det, .05)},
                         "sampled": [{"policy_seed": policy, "episodes": episodes(sampled + shift, .1)}
                                     for policy, shift in ((20000, -.05), (20001, 0), (20002, .05))]})
        return rows

    def aggregate(self, models=None, **kwargs):
        return self.api().aggregate_action_modes(self.models() if models is None else models,
            training_seeds=kwargs.get("training_seeds", [42, 142, 242]),
            policy_seeds=kwargs.get("policy_seeds", [20000, 20001, 20002]),
            scene_seeds=kwargs.get("scene_seeds", [10000, 10001]))

    def test_training_sd_is_computed_after_averaging_scenes_and_policy_repeats(self):
        result = self.aggregate()
        sampled = result["mode_scores"][1]
        self.assertEqual(sampled["action_mode"], "sampled")
        self.assertAlmostEqual(sampled["acs_mean"], .5)
        self.assertAlmostEqual(sampled["acs_std_across_training_seeds"], .2)
        self.assertEqual(sampled["training_seed_count"], 3)
        self.assertEqual(sampled["policy_repeat_count"], 3)

    def test_policy_repeat_sd_is_separate_from_training_sd(self):
        result = self.aggregate()
        sampled = [row for row in result["checkpoint_scores"] if row["action_mode"] == "sampled"]
        self.assertEqual(len(result["policy_repeat_scores"]), 9)
        for row in sampled:
            self.assertAlmostEqual(row["acs_std_across_policy_repeat_means"], .05)

    def test_paired_delta_uses_same_checkpoint_and_scene(self):
        result = self.aggregate()
        self.assertAlmostEqual(result["paired_group_delta"]["acs_delta_mean"], .3)
        self.assertAlmostEqual(result["paired_group_delta"]["acs_delta_std_across_training_seeds"], .1)
        rows = [r for r in result["paired_scene_deltas"] if r["training_seed"] == 42]
        self.assertAlmostEqual(rows[0]["acs_delta"], .15)
        self.assertAlmostEqual(rows[1]["acs_delta"], .25)

    def test_input_order_does_not_change_pairing_or_statistics(self):
        rows = self.models()[::-1]
        for row in rows:
            row["deterministic"]["episodes"].reverse()
            row["sampled"].reverse()
            for sampled in row["sampled"]:
                sampled["episodes"].reverse()
        self.assertEqual(self.aggregate(rows), self.aggregate())

    def test_missing_and_duplicate_training_or_policy_repeats_are_rejected(self):
        api = self.api()
        cases = [self.models()[:2], self.models() + [self.models()[0]]]
        for change in ("missing", "duplicate"):
            rows = self.models()
            if change == "missing":
                rows[0]["sampled"].pop()
            else:
                rows[0]["sampled"].append(copy.deepcopy(rows[0]["sampled"][0]))
            cases.append(rows)
        for rows in cases:
            with self.subTest(count=len(rows)), self.assertRaises(ValueError):
                api.aggregate_action_modes(rows, [42, 142, 242], [20000, 20001, 20002], [10000, 10001])

    def test_declared_duplicate_seeds_and_too_few_training_seeds_are_rejected(self):
        for key, seeds in (("training_seeds", [42, 142]), ("training_seeds", [42, 142, 142]),
                           ("policy_seeds", [20000, 20000, 20002]), ("scene_seeds", [10000, 10000])):
            with self.subTest(key=key, seeds=seeds), self.assertRaises(ValueError):
                self.aggregate(**{key: seeds})

    def test_missing_duplicate_or_nonfinite_scene_scores_are_rejected(self):
        for replacement in (10000, 99999, math.nan):
            rows = self.models()
            episode = rows[0]["sampled"][0]["episodes"][1]
            episode["acs" if math.isnan(replacement) else "seed"] = replacement
            with self.subTest(value=replacement), self.assertRaises(ValueError):
                self.aggregate(rows)

    def records(self):
        config = {"seed": 42, "env": {"max_steps": 2, "map_size": 10}, "model": {"extractor": "mean"},
                  "train": {"episodes": 100}, "agent": {"gamma": .99}}
        provenance = {"git": {"commit": "training", "dirty": False},
                      "versions": {"python": "3.10", "torch_num_threads": 1},
                      "source_sha256": {"env.py": "unchanged", "scripts/evaluate.py": "old"}}
        old = {"evaluation_config": config, "training_config_from_checkpoint": config,
               "checkpoint": {"sha256": "frozen-weight"}, "provenance": provenance,
               "evaluation": {"seeds": [10000, 10001], "device": "cpu", "max_steps": 2, "action_mode": "deterministic"}}
        new = copy.deepcopy(old)
        new["provenance"]["git"]["commit"] = "evaluation"
        new["provenance"]["source_sha256"]["scripts/evaluate.py"] = "new"
        new["evaluation"].update(action_mode="sampled", policy_seed=20000)
        manifest = {"training_commit": "training", "evaluation_commit": "evaluation", "max_steps": 2,
                    "scene_seeds": [10000, 10001], "source_sha256": copy.deepcopy(new["provenance"]["source_sha256"])}
        return old, new, manifest

    def test_new_evaluation_commit_accepts_frozen_checkpoint_and_environment(self):
        api = self.api()
        old, new, manifest = self.records()
        api.check_evaluation_pair(old, new, manifest, "sampled", 20000)

    def test_changed_weights_environment_budget_source_or_mode_are_rejected(self):
        api = self.api()
        for field in ("weights", "env", "budget", "source", "commit", "mode", "policy", "versions"):
            old, new, manifest = self.records()
            if field == "weights": new["checkpoint"]["sha256"] = "changed"
            if field == "env": new["evaluation_config"]["env"]["map_size"] = 20
            if field == "budget": new["training_config_from_checkpoint"]["train"]["episodes"] = 200
            if field == "source": new["provenance"]["source_sha256"]["env.py"] = "changed"
            if field == "commit": new["provenance"]["git"]["commit"] = "different"
            if field == "mode": new["evaluation"]["action_mode"] = "deterministic"
            if field == "policy": new["evaluation"]["policy_seed"] = 30000
            if field == "versions": new["provenance"]["versions"]["torch_num_threads"] = 2
            with self.subTest(field=field), self.assertRaises(ValueError):
                api.check_evaluation_pair(old, new, manifest, "sampled", 20000)

    def test_existing_results_directory_is_preserved(self):
        api = self.api()
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "keep.json"
            path.write_text("keep", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                api.write_outputs({}, root)
            self.assertEqual(path.read_text(), "keep")

    def test_full_precision_summary_csv_and_paired_rows_are_exported(self):
        api = self.api()
        result = self.aggregate()
        result["summary"] = {"groups": result["mode_scores"], "cases": [], "acs": .1234567890123456}
        result["trajectory_diagnostics"] = []
        result["evaluation_scenes"] = []
        result["group_scores"] = result["mode_scores"]
        with tempfile.TemporaryDirectory() as root:
            output = Path(root) / "new"
            api.write_outputs(result, output)
            self.assertEqual(json.loads((output / "summary.json").read_text())["acs"], .1234567890123456)
            self.assertIn("0.15", (output / "paired_scene_deltas.csv").read_text())
            self.assertIn("std_across_training_seeds", (output / "group_scores.csv").read_text())

    def test_manifest_reads_real_files_and_detects_a_corrupted_trajectory(self):
        api = self.api()
        old, new, manifest = self.records()
        trace = {"positions_m": np.array([[[5., 5.]], [[10., 5.]], [[10., 5.]]]),
                 "energy_j": np.array([[100.], [90.], [80.]]),
                 "coverage_count": np.array([[0., 0.], [1., 0.], [2., 1.]]),
                 "physical_coverage": np.ones((2, 1, 2), dtype=bool),
                 "communication_success": np.array([[[True, False]], [[True, True]]]),
                 "poi_positions_m": np.array([[2., 2.], [8., 8.]])}
        manifest.update(training_seeds=[42, 142, 242], policy_seeds=[20000, 20001, 20002],
                        raw_archive_sha256="raw-hash", groups=[{"name": "mean", "runs": []}])
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            def write(path, payload):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(payload), encoding="utf-8")
            for seed in manifest["training_seeds"]:
                formal, diagnostic = root / f"formal-{seed}", root / f"diagnostic-{seed}"
                baseline = copy.deepcopy(old)
                baseline["evaluation_config"]["seed"] = seed
                baseline["training_config_from_checkpoint"]["seed"] = seed
                baseline["episodes"] = []
                for scene in manifest["scene_seeds"]:
                    path = formal / "evaluation" / f"trajectory_seed_{scene}.npz"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(path, **trace)
                    baseline["episodes"].append({"seed": scene, "acs": .75, "fairness": .9, "steps": 2,
                        "trajectory_file": path.name, "trajectory_sha256": api.sha256(path)})
                write(formal / "evaluation/evaluation.json", baseline)
                write(formal / "train/training.json", {"status": "completed", "checkpoint": baseline["checkpoint"],
                    "effective_config": baseline["evaluation_config"], "provenance": baseline["provenance"],
                    "training": {"master_seed": seed, "episodes": 100, "initialization": "random", "action_mode": "sampled"}})
                for policy in (None, 20000, 20001, 20002):
                    payload = copy.deepcopy(baseline)
                    payload["provenance"] = copy.deepcopy(new["provenance"])
                    if policy is not None:
                        payload["evaluation"].update(action_mode="sampled", policy_seed=policy)
                    job = diagnostic / ("deterministic" if policy is None else f"sampled-policy{policy}") / "evaluation"
                    job.mkdir(parents=True)
                    for episode in payload["episodes"]:
                        (job / episode["trajectory_file"]).write_bytes((formal / "evaluation" / episode["trajectory_file"]).read_bytes())
                        if policy is not None:
                            episode["sampling_seed"] = int(np.random.SeedSequence([policy, episode["seed"]]).generate_state(1, dtype=np.uint64)[0])
                    write(job / "evaluation.json", payload)
                manifest["groups"][0]["runs"].append({"training_seed": seed, "folder": diagnostic.name, "formal_folder": formal.name})
            path = root / "manifest.json"
            write(path, manifest)
            result = api.analyze_manifest(path)
            self.assertEqual(len(result["evaluation_scenes"]), 24)
            self.assertEqual(len(result["trajectory_diagnostics"]), 24)
            self.assertEqual(result["summary"]["deterministic_arrays_compared"], 36)
            self.assertAlmostEqual(result["group_scores"][1]["acs_mean"], .75)
            self.assertEqual(len(result["summary"]["cases"]), 2)
            (root / "diagnostic-42/sampled-policy20000/evaluation/trajectory_seed_10000.npz").write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "checksum"):
                api.analyze_manifest(path)


if __name__ == "__main__":
    unittest.main()
