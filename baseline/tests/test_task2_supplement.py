"""Supplement protocol tests; runtime integration runs in uav_stable."""

import copy
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

try:
    from scripts import run_task2_supplement as runner
except ImportError:
    runner = None


class SupplementProtocolTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(runner, "The supplement runner is not implemented.")
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.repo = Path(__file__).resolve().parents[1]
        self.config = {
            "env": {"uav_num": 2, "grid_size": 2, "map_size": 100.0,
                    "max_steps": 3, "max_speed": 1.0},
            "model": {"emb_dim": 8, "extractor": "mean", "use_neighbors": True},
            "agent": {}, "train": {"episodes": 100},
        }
        rows = []
        for group in ("mean", "attention", "mean_no_neighbors", "attention_no_neighbors"):
            config = copy.deepcopy(self.config)
            config["model"]["extractor"] = "attention" if group.startswith("attention") else "mean"
            config["model"]["use_neighbors"] = not group.endswith("no_neighbors")
            config_path = self.root / (group + ".json")
            config_path.write_text(json.dumps(config), encoding="utf-8")
            for seed in (42, 142, 242):
                checkpoint = self.root / (group + str(seed) + ".pt")
                checkpoint.write_bytes(b"frozen-checkpoint-fixture")
                rows.append({"group": group, "training_seed": seed,
                             "config": str(config_path), "checkpoint": str(checkpoint)})
        self.manifest = self.root / "inputs.json"
        self.manifest.write_text(json.dumps({"models": rows}), encoding="utf-8")
        self.greedy = self.root / "greedy.json"
        self.greedy.write_text(json.dumps(self.config), encoding="utf-8")
        self.output = self.root / "results"

    def plan(self, **kwargs):
        return runner.build_plan(
            self.manifest, self.greedy, self.output, self.repo, sys.executable, **kwargs,
        )

    def test_protocol_preserves_all_comparisons_and_seed_meanings(self):
        plan = self.plan()
        self.assertEqual(len(plan["jobs"]), 70)
        self.assertEqual(plan["scene_episode_count"], 1400)
        self.assertEqual(plan["training_steps_added"], 0)
        self.assertEqual(plan["scene_seeds"], list(range(10010, 10030)))
        self.assertFalse(self.output.exists())
        trained = [j for j in plan["jobs"] if j["kind"] == "trained"]
        untrained = [j for j in plan["jobs"] if j["kind"] == "untrained"]
        uniform = [j for j in plan["jobs"] if j["kind"] == "uniform_random"]
        self.assertEqual((len(trained), len(untrained), len(uniform)), (48, 18, 3))
        self.assertEqual({j["training_seed"] for j in trained}, {42, 142, 242})
        self.assertTrue(all(j["training_seed"] is None for j in untrained + uniform))
        self.assertEqual({j["initialization_seed"] for j in untrained}, {342, 442, 542})
        self.assertTrue(all(j["initialization_seed"] is None for j in uniform))
        self.assertEqual({j["policy_seed"] for j in uniform}, {20003, 20004, 20005})

    def test_smoke_is_explicitly_excluded_from_scientific_results(self):
        plan = self.plan(smoke=True)
        self.assertEqual(len(plan["jobs"]), 12)
        self.assertEqual(plan["scene_episode_count"], 12)
        self.assertFalse(plan["eligible_for_report"])
        self.assertEqual({j["kind"] for j in plan["jobs"]},
                         {"trained", "untrained", "greedy", "uniform_random"})
        self.assertTrue(all(j["config"]["env"]["max_steps"] == 3 for j in plan["jobs"]))

    def test_duplicate_checkpoint_group_seed_is_rejected_before_any_write(self):
        payload = json.loads(self.manifest.read_text(encoding="utf-8"))
        payload["models"][-1] = payload["models"][0]
        self.manifest.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaises(ValueError):
            self.plan()
        self.assertFalse(self.output.exists())

    def test_configuration_mismatch_cannot_be_silently_compared(self):
        config_path = self.root / "attention.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        config["env"]["map_size"] = 999.0
        config_path.write_text(json.dumps(config), encoding="utf-8")
        with self.assertRaises(ValueError):
            self.plan()

    def test_previously_used_scenes_and_duplicate_policy_seeds_are_rejected(self):
        for kwargs in ({"scene_seeds": [10000]}, {"scene_seeds": [10010, 10010]},
                       {"policy_seeds": [20003, 20003]}, {"init_seeds": [42]}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.plan(**kwargs)

    def test_existing_output_is_never_overwritten(self):
        self.output.mkdir()
        sentinel = self.output / "keep.txt"
        sentinel.write_text("keep", encoding="utf-8")
        with self.assertRaises(FileExistsError):
            self.plan()
        self.assertEqual(sentinel.read_text(encoding="utf-8"), "keep")

    def test_relative_manifest_paths_are_rejected(self):
        payload = json.loads(self.manifest.read_text(encoding="utf-8"))
        payload["models"][0]["checkpoint"] = "model.pt"
        self.manifest.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaises(ValueError):
            self.plan()

    def test_child_failure_retains_exitcode_stdout_stderr_and_argument_boundaries(self):
        job_dir = self.root / "failed-child"
        record = runner.execute_logged(
            [sys.executable, "-c",
             "import sys; print(sys.argv[1]); print('failure', file=sys.stderr); sys.exit(7)",
             "a path with spaces"], self.repo, job_dir,
        )
        self.assertEqual(record["exit_code"], 7)
        self.assertIn("a path with spaces", (job_dir / "stdout.log").read_text())
        self.assertIn("failure", (job_dir / "stderr.log").read_text())
        self.assertEqual(json.loads((job_dir / "process.json").read_text())["exit_code"], 7)
        with self.assertRaises(FileExistsError):
            runner.execute_logged([sys.executable, "-c", "pass"], self.repo, job_dir)

    def test_changed_checkpoint_is_detected_before_worker_launch(self):
        plan = self.plan()
        Path(plan["jobs"][0]["checkpoint"]).write_bytes(b"changed")
        with self.assertRaises(ValueError):
            runner.verify_inputs(plan)

    def test_historical_checkpoint_hash_mismatch_is_rejected_during_preflight(self):
        payload = json.loads(self.manifest.read_text(encoding="utf-8"))
        payload["models"][0]["checkpoint_sha256"] = "0" * 64
        self.manifest.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaises(ValueError):
            self.plan()
        self.assertFalse(self.output.exists())

    def test_failed_worker_cannot_produce_complete_status_and_evidence_is_hashed(self):
        external = self.root / "isolated-worker-fixture"
        (external / "scripts").mkdir(parents=True)
        (external / "scripts" / "run_task2_supplement.py").write_text(
            "import sys; print('failed before evaluation'); sys.exit(7)", encoding="utf-8",
        )
        plan = runner.build_plan(self.manifest, self.greedy, self.output, external, sys.executable)
        self.assertEqual(runner.run_plan(plan), 1)
        status = json.loads((self.output / "status.json").read_text(encoding="utf-8"))
        self.assertEqual(status["status"], "failed")
        self.assertEqual(status["child_exit_code"], 7)
        self.assertEqual(status["completed_jobs"], [])
        artifacts = json.loads((self.output / "artifact-manifest.json").read_text(encoding="utf-8"))
        first_log = "jobs/trained-mean-train42-deterministic/stdout.log"
        self.assertEqual(artifacts["sha256"][first_log], runner.sha256_file(self.output / first_log))

    def test_zero_exit_cannot_replace_missing_or_tampered_trajectories(self):
        job = self.plan()["jobs"][0]
        directory = self.root / "evaluation"
        directory.mkdir()
        with self.assertRaises((ValueError, FileNotFoundError)):
            runner.verify_evaluation(job, directory)
        job["scene_seeds"] = [10010]
        trace = directory / "trajectory_seed_10010.npz"
        trace.write_bytes(b"recorded-trace")
        payload = {
            "evaluation_config": job["config"],
            "evaluation": {"seeds": [10010], "action_mode": "deterministic"},
            "checkpoint": {"sha256": job["checkpoint_sha256"]},
            "episodes": [{"seed": 10010, "acs": 0.2, "fairness": 0.5,
                          "trajectory_file": trace.name,
                          "trajectory_sha256": runner.sha256_file(trace)}],
        }
        (directory / "evaluation.json").write_text(json.dumps(payload), encoding="utf-8")
        runner.verify_evaluation(job, directory)
        trace.write_bytes(b"altered-trace")
        with self.assertRaises(ValueError):
            runner.verify_evaluation(job, directory)

    def test_plan_only_cli_creates_no_results_directory(self):
        result = subprocess.run(
            [sys.executable, "-m", "scripts.run_task2_supplement", "--trained-manifest",
             str(self.manifest), "--greedy-config", str(self.greedy), "--output-dir",
             str(self.output), "--repo-root", str(self.repo), "--python", sys.executable,
             "--plan-only"], cwd=self.repo, text=True, capture_output=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)["scene_episode_count"], 1400)
        self.assertFalse(self.output.exists())


_HAS_RUNTIME = all(importlib.util.find_spec(name) is not None
                   for name in ("torch", "numpy", "gymnasium", "yaml"))


@unittest.skipUnless(_HAS_RUNTIME, "Run runtime integration in the server's uav_stable environment.")
class SupplementRuntimeTests(unittest.TestCase):
    def setUp(self):
        self.assertIsNotNone(runner)
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        import yaml
        repo = Path(__file__).resolve().parents[1]
        self.config = yaml.safe_load((repo / "configs/physical_mean.yaml").read_text(encoding="utf-8"))
        self.config["env"].update(uav_num=2, grid_size=2, max_steps=3)
        self.config["model"]["emb_dim"] = 8

    def job(self, kind, name, scenes):
        directory = self.root / name
        directory.mkdir()
        return {"id": name, "kind": kind, "group": "mean" if kind == "untrained" else kind,
                "training_seed": None, "initialization_seed": 342 if kind == "untrained" else None,
                "policy_seed": 20003, "action_mode": "sampled" if kind == "untrained" else "uniform_random",
                "config": self.config, "scene_seeds": scenes, "device": "cpu",
                "job_dir": str(directory), "output_dir": str(directory / "evaluation"),
                "training_steps_added": 0}

    def test_uniform_actions_replay_by_scene_independently_of_job_order(self):
        import numpy as np
        first = self.job("uniform_random", "forward", [10010, 10011])
        second = self.job("uniform_random", "reverse", [10011, 10010])
        runner.run_worker(first)
        runner.run_worker(second)
        for seed in (10010, 10011):
            with np.load(Path(first["output_dir"]) / f"trajectory_seed_{seed}.npz") as a:
                with np.load(Path(second["output_dir"]) / f"trajectory_seed_{seed}.npz") as b:
                    np.testing.assert_array_equal(a["normalized_actions"], b["normalized_actions"])
                    np.testing.assert_array_equal(a["positions_m"], b["positions_m"])
                    self.assertTrue(np.all(np.abs(a["normalized_actions"]) <= 1))
        runner.verify_evaluation(first, Path(first["output_dir"]))

    def test_untrained_checkpoint_has_no_training_seed_and_is_preserved(self):
        job = self.job("untrained", "initialized", [10010])
        runner.run_worker(job)
        payload = json.loads((Path(job["output_dir"]) / "evaluation.json").read_text())
        self.assertEqual(payload["policy"]["initialization_seed"], 342)
        self.assertIsNone(payload["policy"]["training_seed"])
        self.assertEqual(payload["policy"]["training_steps"], 0)
        self.assertIsNone(payload["training_config_from_checkpoint"])
        self.assertTrue((Path(job["job_dir"]) / "initialized.pt").is_file())
        runner.verify_evaluation(job, Path(job["output_dir"]))


if __name__ == "__main__":
    unittest.main()
