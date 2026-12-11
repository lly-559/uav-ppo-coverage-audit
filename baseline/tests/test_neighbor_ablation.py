"""Neighbor ablation hides policy observations without changing the environment.

Random agents and very short rollouts here are test fixtures, not experiment
results. Both feature extractors must use the same switch during act/update.
"""

import copy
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
from scripts.train import train


class NeighborAblationTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(2026)
        self.own = self.rng.uniform(0.1, 0.9, (3, 4)).astype(np.float32)
        self.poi = self.rng.uniform(0.0, 1.0, (5, 4)).astype(np.float32)
        self.neighbors = self.rng.uniform(0.0, 1.0, (3, 2, 5)).astype(np.float32)
        self.neighbors[..., 4] = 1.0
        self.obs = (self.own, self.poi, self.neighbors)

    def agent(self, extractor, **kwargs):
        try:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(2026)
                return PPOAgent(emb_dim=8, extractor_type=extractor, **kwargs)
        except TypeError as exc:
            if "unexpected keyword argument 'use_neighbors'" in str(exc):
                self.fail("PPOAgent is missing the use_neighbors observation switch.")
            raise

    def test_default_matches_enabled_mode_and_uses_visible_neighbors(self):
        changed = self.neighbors.copy()
        changed[..., :4] += 3.0
        for extractor in ("mean", "attention"):
            with self.subTest(extractor=extractor):
                default = self.agent(extractor)
                enabled = self.agent(extractor, use_neighbors=True)
                enabled.load_state_dict(default.state_dict())
                first = default.act(self.obs, deterministic=True)
                explicit = enabled.act(self.obs, deterministic=True)
                for actual, expected in zip(explicit, first):
                    np.testing.assert_array_equal(actual, expected)
                second = enabled.act((self.own, self.poi, changed), deterministic=True)
                self.assertGreater(float(np.max(np.abs(first[0] - second[0]))), 1e-6)

    def test_masked_actions_log_prob_and_value_ignore_neighbor_values(self):
        changed = self.neighbors.copy()
        changed[..., :4] = -7.0
        # Keep visibility true: the switch must hide otherwise visible neighbors.
        original = tuple(value.copy() for value in self.obs)
        for extractor in ("mean", "attention"):
            with self.subTest(extractor=extractor):
                masked = self.agent(extractor, use_neighbors=False)
                reference = self.agent(extractor)
                reference.load_state_dict(masked.state_dict())
                first = masked.act(self.obs, deterministic=True)
                second = masked.act((self.own, self.poi, changed), deterministic=True)
                empty_information = reference.act(
                    (self.own, self.poi, np.zeros_like(self.neighbors)), deterministic=True,
                )
                for actual, expected, zeroed in zip(first, second, empty_information):
                    np.testing.assert_array_equal(actual, expected)
                    np.testing.assert_array_equal(actual, zeroed)
                for actual, expected in zip(self.obs, original):
                    np.testing.assert_array_equal(actual, expected)

    def test_single_uav_and_old_state_dict_keep_the_output_contract(self):
        obs = (self.own[:1], self.poi, np.empty((1, 0, 5), dtype=np.float32))
        for extractor in ("mean", "attention"):
            with self.subTest(extractor=extractor):
                legacy = self.agent(extractor)
                masked = self.agent(extractor, use_neighbors=False)
                masked.load_state_dict(legacy.state_dict(), strict=True)
                features = masked._features(obs)
                self.assertEqual(tuple(features.shape), (1, 20))
                self.assertTrue(torch.isfinite(features).all())
                for actual, expected in zip(
                    masked.act(obs, deterministic=True), legacy.act(obs, deterministic=True),
                ):
                    np.testing.assert_array_equal(actual, expected)

    def test_ppo_update_cannot_learn_from_masked_neighbor_features(self):
        for extractor in ("mean", "attention"):
            with self.subTest(extractor=extractor):
                agent = self.agent(extractor, use_neighbors=False)
                before = {name: value.detach().clone() for name, value in agent.named_parameters()}
                rollout = []
                for step, reward in enumerate((0.1, 0.7)):
                    action, logp, value = agent.act(self.obs, deterministic=True)
                    rollout.append({
                        "obs": self.obs, "action": action, "log_prob": logp,
                        "value": value, "reward": reward, "done": step == 1,
                    })
                losses = agent.update(rollout)
                self.assertTrue(all(np.isfinite(value) for value in losses.values()))
                for name, parameter in agent.extractor.neighbor_embed.named_parameters():
                    torch.testing.assert_close(
                        parameter, before[f"extractor.neighbor_embed.{name}"], rtol=0, atol=0,
                    )
                    if parameter.grad is not None:
                        self.assertEqual(torch.count_nonzero(parameter.grad).item(), 0)
                self.assertFalse(torch.equal(agent.critic.weight, before["critic.weight"]))

    def test_non_boolean_switch_is_rejected(self):
        for value in ("false", "true", 0, 1, None):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.agent("mean", use_neighbors=value)

    def test_training_passes_the_model_switch_to_ppo(self):
        with open("configs/default.yaml", encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
        config["env"].update(uav_num=3, grid_size=3, max_steps=2, comm_range=10000.0)
        config["model"].update(emb_dim=8, use_neighbors=False)
        for extractor in ("mean", "attention"):
            with self.subTest(extractor=extractor), tempfile.TemporaryDirectory() as directory:
                config["model"]["extractor"] = extractor
                with torch.random.fork_rng(devices=[]):
                    torch.manual_seed(config["seed"])
                    initial = PPOAgent(emb_dim=8, extractor_type=extractor).state_dict()
                checkpoint = Path(directory) / "masked.pt"
                train(config, episodes=1, output=str(checkpoint))
                saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
                self.assertIs(saved["config"]["model"]["use_neighbors"], False)
                for name in ("extractor.neighbor_embed.weight", "extractor.neighbor_embed.bias"):
                    torch.testing.assert_close(saved["state_dict"][name], initial[name], rtol=0, atol=0)
                self.assertFalse(torch.equal(saved["state_dict"]["critic.weight"], initial["critic.weight"]))

    def test_evaluation_masks_policy_input_and_keeps_physical_configuration(self):
        with open("configs/physical_mean.yaml", encoding="utf-8") as handle:
            base = yaml.safe_load(handle)
        base["env"].update(uav_num=3, grid_size=3, max_steps=2)
        base["model"].update(emb_dim=8, use_neighbors=False)
        for extractor in ("mean", "attention"):
            with self.subTest(extractor=extractor), tempfile.TemporaryDirectory() as directory:
                config = copy.deepcopy(base)
                config["model"]["extractor"] = extractor
                source = self.agent(extractor)
                env = make_env(config["env"])
                own, poi, neighbors = env.reset(seed=10003)[0]
                self.assertTrue(np.any(neighbors[..., 4] > 0.5))
                expected = source.act((own, poi, np.zeros_like(neighbors)), deterministic=True)[0]
                checkpoint = Path(directory) / "random-test-policy.pt"
                torch.save({"state_dict": source.state_dict(), "config": config}, checkpoint)
                output = Path(directory) / "evaluation"
                evaluate(config, str(checkpoint), seeds=[10003], output_dir=str(output))
                payload = json.loads((output / "evaluation.json").read_text(encoding="utf-8"))
                self.assertEqual(payload["evaluation_config"]["env"], base["env"])
                self.assertIs(payload["evaluation_config"]["model"]["use_neighbors"], False)
                with np.load(output / "trajectory_seed_10003.npz", allow_pickle=False) as trace:
                    np.testing.assert_allclose(trace["normalized_actions"][0], expected, rtol=1e-6, atol=1e-7)
                    self.assertEqual(trace["communication_success"].shape, (2, 3, 9))
                    # Replay the recorded actions in the original physical environment.
                    # Observation ablation must preserve interference and radio energy.
                    self.assertTrue(np.all(trace["neighbor_energy_j"][0] > 0))
                    for step in range(2):
                        info = env.step(trace["actions_m_s_rad"][step])[4]
                        np.testing.assert_array_equal(trace["positions_m"][step + 1], env.uav_pos)
                        np.testing.assert_array_equal(trace["energy_j"][step + 1], env.energy)
                        np.testing.assert_array_equal(
                            trace["communication_success"][step], info["communication_success"],
                        )
                self.assertEqual(config["env"], base["env"])


if __name__ == "__main__":
    unittest.main()
