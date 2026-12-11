import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
import yaml

from envs.uav_coverage_env import MultiUAVCoverageEnv
from extractors import HierarchicalFeatureExtractor
from scripts.evaluate import evaluate
from scripts.train import train
from transformers.cross_attention_block import CrossAttentionBlock


class StarterTests(unittest.TestCase):
    def test_central_random_start_and_seed(self):
        env = MultiUAVCoverageEnv(uav_num=3, grid_size=3, max_steps=4)
        obs1, _ = env.reset(seed=7)
        pos1 = env.uav_pos.copy()
        env.reset(seed=7)
        np.testing.assert_array_equal(pos1, env.uav_pos)
        self.assertTrue(np.all((pos1 >= 400) & (pos1 <= 600)))
        self.assertEqual(obs1[0].shape, (3, 4))
        self.assertEqual(obs1[1].shape, (9, 4))
        self.assertEqual(obs1[2].shape, (3, 2, 5))

    def test_environment_metrics_and_horizon(self):
        env = MultiUAVCoverageEnv(uav_num=2, grid_size=3, max_steps=3)
        env.reset(seed=1)
        for step in range(3):
            _, reward, terminated, truncated, info = env.step(
                np.zeros((2, 2), dtype=np.float32)
            )
            self.assertEqual(reward.shape, (2,))
            self.assertFalse(terminated)
            self.assertEqual(truncated, step == 2)
            self.assertTrue(0 <= info["acs"] <= 1)
            self.assertTrue(0 <= info["fairness"] <= 1)

    def test_masked_attention_contract(self):
        block = CrossAttentionBlock(4)
        query = torch.zeros(2, 1, 4)
        values = torch.randn(2, 3, 4)
        mask = torch.tensor([[True, False, True], [False, False, False]])
        output, weights = block(query, values, mask)
        self.assertEqual(output.shape, (2, 1, 4))
        self.assertEqual(weights.ndim, 4)
        self.assertEqual(weights.shape[0], 2)
        self.assertEqual(weights.shape[-2:], (1, 3))
        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue(torch.isfinite(weights).all())
        torch.testing.assert_close(weights[0, :, 0, 1], torch.zeros(weights.shape[1]))
        torch.testing.assert_close(
            weights[0].sum(dim=-1), torch.ones(weights.shape[1], 1)
        )
        torch.testing.assert_close(weights[1], torch.zeros_like(weights[1]))

    def test_extractor_variable_sizes_and_gradients(self):
        model = HierarchicalFeatureExtractor(emb_dim=8)
        for n_agents, n_poi in ((2, 9), (4, 25)):
            own = torch.randn(n_agents, 4, requires_grad=True)
            poi = torch.randn(n_agents, n_poi, 4)
            neighbors = torch.randn(n_agents, n_agents - 1, 5)
            neighbors[..., 4] = 0.0  # No visible neighbors must be safe.
            features = model(own, poi, neighbors)
            self.assertEqual(features.shape, (n_agents, model.output_dim))
            self.assertTrue(torch.isfinite(features).all())
            features.sum().backward()
            self.assertTrue(torch.isfinite(own.grad).all())

    def test_training_and_evaluation_smoke(self):
        with open("configs/default.yaml", encoding="utf-8") as handle:
            config = yaml.safe_load(handle)
        config["env"].update(uav_num=2, grid_size=3, max_steps=4)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = str(Path(directory) / "starter.pt")
            metrics = train(config, episodes=1, output=checkpoint)
            self.assertTrue(Path(checkpoint).exists())
            self.assertTrue(np.isfinite(metrics["policy_loss"]))
            scores = evaluate(config, checkpoint, episodes=1)
            self.assertTrue(0 <= scores["acs"] <= 1)
            self.assertTrue(0 <= scores["fairness"] <= 1)


if __name__ == "__main__":
    unittest.main()
