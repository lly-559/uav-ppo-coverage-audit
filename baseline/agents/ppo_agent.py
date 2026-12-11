"""Small parameter-sharing PPO baseline.

Students may improve the algorithm, but the required paper-specific task is
replacing uniform pooling with masked multi-head attention. No pre-training.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

from extractors import HierarchicalFeatureExtractor, MeanPoolingFeatureExtractor


class PPOAgent(nn.Module):
    def __init__(
        self,
        emb_dim: int = 32,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        learning_rate: float = 3e-4,
        update_epochs: int = 2,
        device: str = "cpu",
        extractor_type: str = "mean",
        use_neighbors: bool = True,
    ):
        super().__init__()
        if not isinstance(use_neighbors, bool):
            raise ValueError("use_neighbors must be a boolean.")
        self.use_neighbors = use_neighbors
        if extractor_type == "mean":
            self.extractor = MeanPoolingFeatureExtractor(emb_dim)
        elif extractor_type == "attention":
            self.extractor = HierarchicalFeatureExtractor(emb_dim)
        else:
            raise ValueError("extractor_type must be 'mean' or 'attention'.")
        self.actor = nn.Linear(self.extractor.output_dim, 2)
        self.critic = nn.Linear(self.extractor.output_dim, 1)
        self.log_std = nn.Parameter(torch.full((2,), -0.5))
        self.gamma = float(gamma)
        self.gae_lambda = float(gae_lambda)
        self.clip_eps = float(clip_eps)
        self.update_epochs = int(update_epochs)
        self.device = torch.device(device)
        self.to(self.device)
        self.optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)

    def _features(self, obs):
        own, poi, neighbors = obs
        own = torch.as_tensor(own, dtype=torch.float32, device=self.device)
        poi = torch.as_tensor(poi, dtype=torch.float32, device=self.device)
        neighbors = torch.as_tensor(neighbors, dtype=torch.float32, device=self.device)
        if not self.use_neighbors:
            # Shared by act() and update(): hide all neighbor fields, including
            # visibility, without mutating observations or changing physics.
            neighbors = torch.zeros_like(neighbors)
        batch = own.shape[0]
        if poi.ndim == 2:
            poi = poi.unsqueeze(0).expand(batch, -1, -1)
        return self.extractor(own, poi, neighbors)

    def _distribution(self, features):
        mean = self.actor(features)
        std = self.log_std.clamp(-3.0, 1.0).exp()
        return torch.distributions.Normal(mean, std)

    @staticmethod
    def _log_prob(dist, action):
        action = action.clamp(-1 + 1e-6, 1 - 1e-6)
        pre_tanh = torch.atanh(action)
        return (
            dist.log_prob(pre_tanh)
            - torch.log(1 - action.square() + 1e-6)
        ).sum(dim=-1)

    @torch.no_grad()
    def act(self, obs, deterministic: bool = False):
        features = self._features(obs)
        dist = self._distribution(features)
        raw = dist.mean if deterministic else dist.sample()
        action = torch.tanh(raw)
        log_prob = self._log_prob(dist, action)
        value = self.critic(features).squeeze(-1)
        return (
            action.cpu().numpy(),
            log_prob.cpu().numpy(),
            value.cpu().numpy(),
        )

    @staticmethod
    def physical_actions(normalized, max_speed: float):
        normalized = np.asarray(normalized, dtype=np.float32)
        speed = (normalized[:, 0] + 1) * 0.5 * max_speed
        heading = normalized[:, 1] * math.pi
        return np.stack((speed, heading), axis=-1).astype(np.float32)

    def update(self, trajectory: list[dict]) -> dict[str, float]:
        """One full-episode PPO update; rewards are shared by all UAVs."""
        if not trajectory:
            raise ValueError("Cannot update from an empty trajectory.")
        steps = len(trajectory)
        agents = len(trajectory[0]["value"])
        rewards = np.stack(
            [np.full(agents, row["reward"], dtype=np.float32) for row in trajectory]
        )
        values = np.stack([row["value"] for row in trajectory]).astype(np.float32)
        dones = np.asarray([row["done"] for row in trajectory], dtype=np.float32)
        advantages = np.zeros_like(values)
        running = np.zeros(agents, dtype=np.float32)
        for t in reversed(range(steps)):
            next_value = values[t + 1] if t + 1 < steps else np.zeros(agents)
            delta = rewards[t] + self.gamma * next_value * (1 - dones[t]) - values[t]
            running = delta + self.gamma * self.gae_lambda * (1 - dones[t]) * running
            advantages[t] = running
        returns = advantages + values

        own = np.stack([row["obs"][0] for row in trajectory])
        poi = np.stack([row["obs"][1] for row in trajectory])
        neighbors = np.stack([row["obs"][2] for row in trajectory])
        own = own.reshape(steps * agents, -1)
        poi = np.repeat(poi[:, None, :, :], agents, axis=1)
        poi = poi.reshape(steps * agents, poi.shape[2], poi.shape[3])
        neighbors = neighbors.reshape(steps * agents, neighbors.shape[2], 5)
        old_actions = torch.as_tensor(
            np.stack([row["action"] for row in trajectory]).reshape(-1, 2),
            dtype=torch.float32,
            device=self.device,
        )
        old_logp = torch.as_tensor(
            np.stack([row["log_prob"] for row in trajectory]).reshape(-1),
            dtype=torch.float32,
            device=self.device,
        )
        advantage = torch.as_tensor(
            advantages.reshape(-1), dtype=torch.float32, device=self.device
        )
        targets = torch.as_tensor(
            returns.reshape(-1), dtype=torch.float32, device=self.device
        )
        advantage = (advantage - advantage.mean()) / (
            advantage.std(unbiased=False) + 1e-8
        )

        result = {}
        for _ in range(self.update_epochs):
            features = self._features((own, poi, neighbors))
            dist = self._distribution(features)
            logp = self._log_prob(dist, old_actions)
            ratio = (logp - old_logp).exp()
            surrogate = torch.minimum(
                ratio * advantage,
                ratio.clamp(1 - self.clip_eps, 1 + self.clip_eps) * advantage,
            )
            policy_loss = -surrogate.mean()
            value_loss = (self.critic(features).squeeze(-1) - targets).square().mean()
            loss = policy_loss + 0.5 * value_loss - 0.01 * dist.entropy().sum(-1).mean()
            self.optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 0.5)
            self.optimizer.step()
            result = {
                "policy_loss": float(policy_loss.item()),
                "value_loss": float(value_loss.item()),
            }
        return result
