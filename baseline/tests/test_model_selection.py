"""Keep old mean-pooling checkpoints usable while selecting attention by config."""

import tempfile
import unittest
from pathlib import Path

import torch
import yaml

from agents import PPOAgent
from extractors import HierarchicalFeatureExtractor, MeanPoolingFeatureExtractor
from scripts.evaluate import evaluate
from scripts.train import train


def small_config():
    with open("configs/default.yaml", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    config["model"]["emb_dim"] = 8
    config["env"].update(uav_num=2, grid_size=3, max_steps=2)
    return config


class ModelSelectionTests(unittest.TestCase):
    def test_missing_selector_keeps_legacy_mean_extractor(self):
        agent = PPOAgent(emb_dim=8)
        self.assertIsInstance(agent.extractor, MeanPoolingFeatureExtractor)

    def test_explicit_attention_selector_builds_three_stages(self):
        agent = PPOAgent(emb_dim=8, extractor_type="attention")
        self.assertIsInstance(agent.extractor, HierarchicalFeatureExtractor)

    def test_training_honors_mean_selector(self):
        config = small_config()
        config["model"]["extractor"] = "mean"
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = str(Path(directory) / "mean.pt")
            train(config, episodes=1, output=checkpoint)
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)

        self.assertFalse(
            any(name.startswith("extractor.stage1.") for name in saved["state_dict"])
        )

    def test_attention_config_trains_and_evaluates(self):
        config = small_config()
        config["model"]["extractor"] = "attention"
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = str(Path(directory) / "attention.pt")
            train(config, episodes=1, output=checkpoint)
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            scores = evaluate(config, checkpoint, episodes=1)

        self.assertTrue(
            any(name.startswith("extractor.stage1.") for name in saved["state_dict"])
        )
        self.assertTrue(0.0 <= scores["acs"] <= 1.0)
        self.assertTrue(0.0 <= scores["fairness"] <= 1.0)

    def test_legacy_checkpoint_evaluates_without_selector(self):
        config = small_config()
        agent = PPOAgent(emb_dim=8, extractor_type="mean")
        with tempfile.TemporaryDirectory() as directory:
            checkpoint = str(Path(directory) / "legacy.pt")
            torch.save({"state_dict": agent.state_dict(), "config": config}, checkpoint)
            scores = evaluate(config, checkpoint, episodes=1)

        self.assertTrue(0.0 <= scores["acs"] <= 1.0)
        self.assertTrue(0.0 <= scores["fairness"] <= 1.0)


if __name__ == "__main__":
    unittest.main()
