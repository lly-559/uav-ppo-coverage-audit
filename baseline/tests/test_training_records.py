"""Training records must describe actual overrides and preserve prior results.

Tiny CPU rollouts are test fixtures, not formal experiment evidence.
The original train() return value and checkpoint loader remain compatible.
"""

import copy
import csv
import hashlib
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml

from scripts.train import train


class TrainingRecordTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.folder = Path(self.temporary.name)
        with open("configs/physical_mean.yaml", encoding="utf-8") as handle:
            self.config = yaml.safe_load(handle)
        self.config["env"].update(
            uav_num=2, grid_size=2, map_size=100.0, max_steps=7,
            max_speed=1.0, cover_range=30.0, comm_range=1000.0,
        )
        self.config["model"]["emb_dim"] = 8
        self.config["train"]["episodes"] = 5

    def recorded(self, directory, config=None, **kwargs):
        try:
            return train(
                self.config if config is None else config,
                output_dir=str(directory), **kwargs,
            )
        except TypeError as exc:
            if "unexpected keyword argument" in str(exc) and any(
                f"'{name}'" in str(exc) for name in ("output_dir", "seed")
            ):
                self.fail("train() is missing the output_dir/seed recording interface.")
            raise

    def test_checkpoint_saves_actual_budget_and_output_without_mutating_input(self):
        original = copy.deepcopy(self.config)
        checkpoint = self.folder / "legacy-call.pt"
        result = train(self.config, episodes=1, steps=2, output=str(checkpoint))
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.assertEqual(saved["config"]["env"]["max_steps"], 2)
        self.assertEqual(saved["config"]["train"]["episodes"], 1)
        self.assertEqual(Path(saved["config"]["train"]["checkpoint"]), checkpoint.resolve())
        self.assertEqual(self.config, original)
        self.assertTrue({"acs", "fairness", "policy_loss", "value_loss"} <= set(result))

    def test_records_save_full_precision_curves_effective_config_and_provenance(self):
        for extractor, use_neighbors in (("mean", True), ("attention", False)):
            with self.subTest(extractor=extractor, use_neighbors=use_neighbors):
                config = copy.deepcopy(self.config)
                config["model"].update(extractor=extractor, use_neighbors=use_neighbors)
                original = copy.deepcopy(config)
                output = self.folder / extractor
                result = self.recorded(output, config, episodes=2, steps=3, seed=17)
                self.assertEqual(config, original)
                payload = json.loads((output / "training.json").read_text(encoding="utf-8"))
                effective = yaml.safe_load((output / "config.yaml").read_text(encoding="utf-8"))
                checkpoint = output / "model.pt"
                saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
                self.assertEqual(payload["requested_config"], original)
                self.assertEqual(payload["effective_config"], effective)
                self.assertEqual(saved["config"], effective)
                self.assertEqual(effective["seed"], 17)
                self.assertEqual(effective["env"]["max_steps"], 3)
                self.assertEqual(effective["train"]["episodes"], 2)
                self.assertEqual(effective["model"]["extractor"], extractor)
                self.assertIs(effective["model"]["use_neighbors"], use_neighbors)
                self.assertEqual(Path(effective["train"]["checkpoint"]), checkpoint.resolve())
                training = payload["training"]
                self.assertEqual(training["master_seed"], 17)
                self.assertEqual(training["environment_seeds"], [17, 18])
                self.assertEqual(training["environment_steps"], 6)
                self.assertEqual(training["agent_samples"], 12)
                self.assertEqual(training["initialization"], "random")
                self.assertEqual(training["action_mode"], "sampled")
                self.assertEqual(training["device"], "cpu")
                self.assertGreaterEqual(training["duration_seconds"], 0)
                self.assertEqual(payload["checkpoint"]["sha256"], hashlib.sha256(checkpoint.read_bytes()).hexdigest())
                self.assertEqual(payload["curve"]["file"], "training.csv")
                self.assertEqual(payload["curve"]["sha256"], hashlib.sha256((output / "training.csv").read_bytes()).hexdigest())
                self.assertEqual(payload["provenance"]["versions"]["torch"], str(torch.__version__))
                for name in ("scripts/train.py", "scripts/training_records.py"):
                    self.assertEqual(
                        payload["provenance"]["source_sha256"][name], hashlib.sha256(Path(name).read_bytes()).hexdigest(),
                    )
                with (output / "training.csv").open(encoding="utf-8", newline="") as handle:
                    rows = list(csv.DictReader(handle))
                self.assertEqual(len(rows), 2)
                self.assertEqual([int(row["episode"]) for row in rows], [1, 2])
                self.assertEqual([int(row["scene_seed"]) for row in rows], [17, 18])
                self.assertEqual([int(row["steps"]) for row in rows], [3, 3])
                self.assertEqual([int(row["environment_steps"]) for row in rows], [3, 6])
                self.assertEqual([int(row["agent_samples"]) for row in rows], [6, 12])
                for row in rows:
                    for name in ("acs", "fairness", "reward_sum", "policy_loss", "value_loss", "min_remaining_energy_j"):
                        self.assertTrue(np.isfinite(float(row[name])), name)
                    self.assertEqual(int(row["depleted_uavs"]), 0)
                    self.assertEqual(row["terminated"], "False")
                    self.assertEqual(row["truncated"], "True")
                for name in ("acs", "fairness", "policy_loss", "value_loss"):
                    self.assertEqual(float(rows[-1][name]), float(result[name]))

    def test_cli_seed_and_budget_overrides_are_recorded(self):
        config_file = self.folder / "requested.yaml"
        config_file.write_text(yaml.safe_dump(self.config), encoding="utf-8")
        output = self.folder / "cli"
        command = [
            sys.executable, "-m", "scripts.train", "--config", str(config_file),
            "--episodes", "1", "--steps", "2", "--seed", "23", "--device", "cpu",
            "--output-dir", str(output),
        ]
        run = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        payload = json.loads((output / "training.json").read_text(encoding="utf-8"))
        self.assertEqual(payload["training"]["master_seed"], 23)
        self.assertEqual(payload["training"]["environment_seeds"], [23])
        self.assertEqual(payload["training"]["environment_steps"], 2)
        self.assertEqual(payload["training"]["agent_samples"], 4)
        self.assertEqual(payload["effective_config"]["env"]["max_steps"], 2)
        self.assertEqual(payload["effective_config"]["train"]["episodes"], 1)
        self.assertEqual(payload["requested_config"]["env"]["max_steps"], 7)
        self.assertEqual(payload["requested_config"]["train"]["episodes"], 5)
        self.assertIn("--seed", payload["provenance"]["invocation"])
        self.assertIn("--output-dir", payload["provenance"]["invocation"])

    def test_repeated_seed_reproduces_weights_and_a_different_seed_changes_them(self):
        config = copy.deepcopy(self.config)
        config["model"].update(extractor="attention", use_neighbors=False)
        weights = []
        for label, seed in (("first", 31), ("repeat", 31), ("different", 32)):
            output = self.folder / label
            self.recorded(output, config, episodes=1, steps=2, seed=seed)
            saved = torch.load(output / "model.pt", map_location="cpu", weights_only=True)
            weights.append(saved["state_dict"])
        self.assertEqual(set(weights[0]), set(weights[1]))
        for name in weights[0]:
            torch.testing.assert_close(weights[0][name], weights[1][name], rtol=0, atol=0)
        self.assertTrue(any(not torch.equal(weights[0][name], weights[2][name]) for name in weights[0]))

    def test_existing_results_and_checkpoint_are_not_overwritten(self):
        with self.subTest(target="checkpoint"):
            checkpoint = self.folder / "previous.pt"
            checkpoint.write_bytes(b"preserve-checkpoint")
            with self.assertRaises(FileExistsError):
                train(self.config, episodes=1, steps=1, output=str(checkpoint))
            self.assertEqual(checkpoint.read_bytes(), b"preserve-checkpoint")
        with self.subTest(target="record directory"):
            output = self.folder / "previous"
            output.mkdir()
            sentinel = output / "training.json"
            sentinel.write_text('{"preserve": true}', encoding="utf-8")
            with self.assertRaises(FileExistsError):
                self.recorded(output, episodes=1, steps=1)
            self.assertEqual(sentinel.read_text(encoding="utf-8"), '{"preserve": true}')

    def test_invalid_budget_types_and_seed_values_are_rejected_before_outputs(self):
        cases = (
            ({"episodes": True, "steps": 2}, None),
            ({"episodes": 1.5, "steps": 2}, None),
            ({"episodes": 1, "steps": True}, None),
            ({"episodes": 1, "steps": 2.5}, None),
            ({"episodes": 0, "steps": 2}, None),
            ({"episodes": 1, "steps": 0}, None),
            ({"episodes": 1, "steps": 2}, True),
            ({"episodes": 1, "steps": 2}, 1.5),
            ({"episodes": 1, "steps": 2}, -1),
        )
        for index, (kwargs, invalid_seed) in enumerate(cases):
            with self.subTest(case=index):
                config = copy.deepcopy(self.config)
                if invalid_seed is not None:
                    config["seed"] = invalid_seed
                checkpoint = self.folder / f"invalid-{index}.pt"
                with self.assertRaises(ValueError):
                    train(config, output=str(checkpoint), **kwargs)
                self.assertFalse(checkpoint.exists())


if __name__ == "__main__":
    unittest.main()
