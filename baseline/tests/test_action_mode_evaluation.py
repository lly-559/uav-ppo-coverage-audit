"""Frozen-policy diagnostics keep scene randomness separate from action sampling.

The constant actor below is only a small, hand-checkable test fixture. Formal
experiments continue to use their original trained checkpoint parameters.
"""

import copy
import inspect
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml

from agents import PPOAgent
from scripts.evaluate import evaluate
from scripts.evaluation_records import sha256_file


class ActionModeEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name)
        self.repo = Path(__file__).resolve().parents[1]
        with (self.repo / "configs/physical_mean.yaml").open(encoding="utf-8") as handle:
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
            agent.log_std.fill_(-0.5)
        self.checkpoint = self.folder / "constant-test-actor.pt"
        torch.save({"state_dict": agent.state_dict(), "config": self.config}, self.checkpoint)

    def run_evaluation(self, name, seeds=(10003,), **options):
        # Assert the public API before calling it: the starter's missing
        # option is a test failure with a clear cause, not a fixture error.
        parameters = inspect.signature(evaluate).parameters
        self.assertIn("action_mode", parameters, "evaluate() has no action-mode selection yet")
        self.assertIn("policy_seed", parameters, "evaluate() has no policy-sampling seed yet")
        output = self.folder / name
        scores = evaluate(
            self.config, str(self.checkpoint), seeds=list(seeds),
            output_dir=str(output), **options,
        )
        payload = json.loads((output / "evaluation.json").read_text(encoding="utf-8"))
        traces = {}
        for row in payload["episodes"]:
            with np.load(output / row["trajectory_file"], allow_pickle=False) as trace:
                traces[row["seed"]] = {key: trace[key].copy() for key in trace.files}
        return scores, payload, traces

    def assert_trace_equal(self, left, right):
        self.assertEqual(set(left), set(right))
        for key in left:
            with self.subTest(array=key):
                np.testing.assert_array_equal(left[key], right[key])

    def test_default_preserves_explicit_deterministic_actions_and_metrics(self):
        default_scores, default, default_traces = self.run_evaluation("default")
        scores, explicit, traces = self.run_evaluation(
            "explicit", action_mode="deterministic",
        )
        self.assertEqual(default_scores, scores)
        self.assertEqual(default["evaluation"], explicit["evaluation"])
        self.assertEqual(default["evaluation"]["action_mode"], "deterministic")
        self.assertNotIn("policy_seed", default["evaluation"])
        self.assertNotIn("sampling_seed", default["episodes"][0])
        self.assert_trace_equal(default_traces[10003], traces[10003])
        np.testing.assert_array_equal(traces[10003]["normalized_actions"], np.zeros((3, 2, 2)))

    def test_sampled_actions_replay_from_recorded_seed_as_tanh_gaussian(self):
        _, payload, traces = self.run_evaluation(
            "sampled", action_mode="sampled", policy_seed=20000,
        )
        self.assertEqual(payload["evaluation"]["action_mode"], "sampled")
        self.assertEqual(payload["evaluation"]["policy_seed"], 20000)
        sampling_seed = payload["episodes"][0]["sampling_seed"]
        self.assertIsInstance(sampling_seed, int)
        self.assertGreaterEqual(sampling_seed, 0)
        self.assertLess(sampling_seed, 2 ** 64)
        # Independent reference: known mean=0 and log(std)=-0.5. Neither
        # PPOAgent.act() nor the evaluator constructs the expected actions.
        distribution = torch.distributions.Normal(
            torch.zeros((2, 2)), torch.full((2,), -0.5).exp(),
        )
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(sampling_seed)
            expected = torch.stack([
                torch.tanh(distribution.sample()) for _ in range(3)
            ]).numpy()
        actions = traces[10003]["normalized_actions"]
        np.testing.assert_array_equal(actions, expected)
        self.assertGreater(float(np.abs(actions).max()), 0.01)
        self.assertTrue(np.all(np.abs(actions) <= 1.0))
        physical = traces[10003]["actions_m_s_rad"]
        np.testing.assert_allclose(physical[..., 0], (actions[..., 0] + 1.0) * 0.5)
        np.testing.assert_allclose(physical[..., 1], actions[..., 1] * np.pi)

    def test_policy_seed_repeats_traces_without_mutating_checkpoint_or_config(self):
        checkpoint_hash = sha256_file(self.checkpoint)
        original_config = copy.deepcopy(self.config)
        scores_a, payload_a, traces_a = self.run_evaluation(
            "repeat-a", action_mode="sampled", policy_seed=20000,
        )
        scores_b, payload_b, traces_b = self.run_evaluation(
            "repeat-b", action_mode="sampled", policy_seed=20000,
        )
        self.assertEqual(scores_a, scores_b)
        self.assertEqual(payload_a["episodes"], payload_b["episodes"])
        self.assert_trace_equal(traces_a[10003], traces_b[10003])
        self.assertEqual(sha256_file(self.checkpoint), checkpoint_hash)
        self.assertEqual(payload_a["checkpoint"]["sha256"], checkpoint_hash)
        self.assertEqual(payload_b["checkpoint"]["sha256"], checkpoint_hash)
        self.assertEqual(self.config, original_config)

    def test_changing_policy_seed_changes_actions_but_keeps_reset_scene(self):
        _, first, first_traces = self.run_evaluation(
            "first-seed", action_mode="sampled", policy_seed=20000,
        )
        _, second, second_traces = self.run_evaluation(
            "second-seed", action_mode="sampled", policy_seed=20001,
        )
        self.assertNotEqual(
            first["episodes"][0]["sampling_seed"], second["episodes"][0]["sampling_seed"],
        )
        left, right = first_traces[10003], second_traces[10003]
        np.testing.assert_array_equal(left["positions_m"][0], right["positions_m"][0])
        np.testing.assert_array_equal(left["poi_positions_m"], right["poi_positions_m"])
        self.assertGreater(
            float(np.abs(left["normalized_actions"] - right["normalized_actions"]).max()),
            1e-5,
        )

    def test_scene_order_and_subset_do_not_change_sampling_stream(self):
        _, first, first_traces = self.run_evaluation(
            "ordered", seeds=(10003, 10007), action_mode="sampled", policy_seed=20000,
        )
        _, reversed_payload, reversed_traces = self.run_evaluation(
            "reversed", seeds=(10007, 10003), action_mode="sampled", policy_seed=20000,
        )
        _, subset, subset_traces = self.run_evaluation(
            "subset", seeds=(10007,), action_mode="sampled", policy_seed=20000,
        )
        first_rows = {row["seed"]: row for row in first["episodes"]}
        reversed_rows = {row["seed"]: row for row in reversed_payload["episodes"]}
        self.assertNotEqual(first_rows[10003]["sampling_seed"], first_rows[10007]["sampling_seed"])
        for seed in (10003, 10007):
            self.assertEqual(first_rows[seed], reversed_rows[seed])
            self.assert_trace_equal(first_traces[seed], reversed_traces[seed])
        self.assertEqual(first_rows[10007], subset["episodes"][0])
        self.assert_trace_equal(first_traces[10007], subset_traces[10007])

    def test_sampled_evaluation_restores_caller_torch_rng_even_without_records(self):
        self.run_evaluation("recorded-rng", action_mode="sampled", policy_seed=20000)
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(1234)
            before = torch.random.get_rng_state().clone()
            evaluate(
                self.config, str(self.checkpoint), seeds=[10003],
                action_mode="sampled", policy_seed=20000,
            )
            self.assertTrue(torch.equal(torch.random.get_rng_state(), before))

    def test_invalid_mode_or_policy_seed_is_rejected_before_output_creation(self):
        invalid = (
            {"action_mode": "unknown"}, {"action_mode": None},
            {"action_mode": "sampled"},
            {"action_mode": "sampled", "policy_seed": -1},
            {"action_mode": "sampled", "policy_seed": True},
            {"action_mode": "sampled", "policy_seed": 3.5},
            {"action_mode": "sampled", "policy_seed": "20000"},
            {"action_mode": "deterministic", "policy_seed": 20000},
        )
        parameters = inspect.signature(evaluate).parameters
        self.assertIn("action_mode", parameters, "evaluate() has no action-mode selection yet")
        for index, options in enumerate(invalid):
            output = self.folder / f"invalid-{index}"
            with self.subTest(options=options), self.assertRaises(ValueError):
                evaluate(
                    self.config, str(self.checkpoint), seeds=[10003],
                    output_dir=str(output), **options,
                )
            self.assertFalse(output.exists())

    def test_sampled_cli_writes_seeded_records(self):
        config_path = self.folder / "config.yaml"
        with config_path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(self.config, handle)
        output = self.folder / "cli"
        process = subprocess.run(
            [sys.executable, "-m", "scripts.evaluate", "--config", str(config_path),
             "--checkpoint", str(self.checkpoint), "--seeds", "10003", "--device", "cpu",
             "--action-mode", "sampled", "--policy-seed", "20000", "--output-dir", str(output)],
            cwd=self.repo, capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
        payload = json.loads((output / "evaluation.json").read_text(encoding="utf-8"))
        self.assertEqual(payload["evaluation"]["action_mode"], "sampled")
        self.assertEqual(payload["evaluation"]["policy_seed"], 20000)
        _, reference, traces = self.run_evaluation(
            "cli-reference", action_mode="sampled", policy_seed=20000,
        )
        self.assertEqual(payload["episodes"], reference["episodes"])
        with np.load(output / payload["episodes"][0]["trajectory_file"], allow_pickle=False) as trace:
            self.assert_trace_equal(dict(trace), traces[10003])


if __name__ == "__main__":
    unittest.main()
