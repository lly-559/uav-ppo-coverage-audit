"""Shared-reward coverage with optional channel and rotary-wing physics.

Without physics_config, the original geometric/simplified-energy baseline
is retained. Explicit physics_config selects flight then hover/service slots.
Neither mode is a claim of exact numerical paper reproduction.
"""

from __future__ import annotations

import math

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from physics.coverage import CoveragePhysics


class MultiUAVCoverageEnv(gym.Env):
    """Shared-reward UAV coverage with continuous (speed, heading) actions."""

    metadata = {"render_modes": []}

    def __init__(
        self,
        uav_num: int = 6,
        grid_size: int = 10,
        map_size: float = 1000.0,
        max_steps: int = 256,
        max_speed: float = 25.0,
        flight_seconds: float = 5.0,
        cover_range: float = 250.0,
        comm_range: float = 500.0,
        center_fraction: float = 0.2,
        battery_joules: float = 3.6e6,
        physics_config: dict | None = None,
    ):
        super().__init__()
        if uav_num < 2 or grid_size < 2 or max_steps < 1:
            raise ValueError("Require at least 2 UAVs, a 2x2 grid, and 1 step.")
        if not 0 < center_fraction <= 1:
            raise ValueError("center_fraction must be in (0, 1].")
        self.uav_num = int(uav_num)
        self.grid_size = int(grid_size)
        self.poi_num = self.grid_size**2
        self.map_size = float(map_size)
        self.max_steps = int(max_steps)
        self.max_speed = float(max_speed)
        self.flight_seconds = float(flight_seconds)
        self.cover_range = float(cover_range)
        self.comm_range = float(comm_range)
        self.center_fraction = float(center_fraction)
        self.battery_joules = float(battery_joules)
        self.physics = None
        if physics_config is not None:
            for name in ("map_size", "max_speed", "battery_joules"):
                value = getattr(self, name)
                if not np.isfinite(value) or value <= 0:
                    raise ValueError(f"{name} must be finite and positive.")
            self.physics = CoveragePhysics(
                physics_config, flight_seconds=self.flight_seconds,
                cover_range=self.cover_range, comm_range=self.comm_range,
            )

        centers = (np.arange(self.grid_size, dtype=np.float32) + 0.5)
        centers *= self.map_size / self.grid_size
        xx, yy = np.meshgrid(centers, centers, indexing="xy")
        self.poi_pos = np.stack((xx.ravel(), yy.ravel()), axis=-1)

        low = np.broadcast_to(
            np.array([0.0, -math.pi], dtype=np.float32), (self.uav_num, 2)
        ).copy()
        high = np.broadcast_to(
            np.array([self.max_speed, math.pi], dtype=np.float32),
            (self.uav_num, 2),
        ).copy()
        self.action_space = spaces.Box(low=low, high=high, dtype=np.float32)
        self.observation_space = spaces.Tuple(
            (
                spaces.Box(-np.inf, np.inf, shape=(self.uav_num, 4), dtype=np.float32),
                spaces.Box(-np.inf, np.inf, shape=(self.poi_num, 4), dtype=np.float32),
                spaces.Box(
                    -np.inf,
                    np.inf,
                    shape=(self.uav_num, self.uav_num - 1, 5),
                    dtype=np.float32,
                ),
            )
        )
        self.t = 0
        self.uav_pos = np.zeros((self.uav_num, 2), dtype=np.float32)
        energy_dtype = np.float64 if self.physics is not None else np.float32
        self.energy = np.zeros(self.uav_num, dtype=energy_dtype)
        self.cover_count = np.zeros(self.poi_num, dtype=np.float32)
        self.current_cover_count = np.zeros(self.poi_num, dtype=np.float32)
        self.physics_diagnostics = {}
        if self.physics is not None:
            self.physics_diagnostics = self.physics.empty_diagnostics(self.uav_num, self.poi_num)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        if options:
            raise ValueError("The teaching environment has no reset options.")
        half_width = self.map_size * self.center_fraction / 2
        center = self.map_size / 2
        self.uav_pos = self.np_random.uniform(
            center - half_width, center + half_width, (self.uav_num, 2)
        ).astype(np.float32)
        self.energy.fill(self.battery_joules)
        self.cover_count.fill(0)
        self.current_cover_count.fill(0)
        self.t = 0
        if self.physics is not None:
            self.physics_diagnostics = self.physics.empty_diagnostics(self.uav_num, self.poi_num)
        return self._get_obs(), self._info()

    def step(self, actions: np.ndarray):
        actions = np.asarray(actions, dtype=np.float32)
        if actions.shape != (self.uav_num, 2):
            raise ValueError(f"Expected actions {(self.uav_num, 2)}, got {actions.shape}.")
        if self.physics is not None and not np.isfinite(actions).all():
            raise ValueError("Physical actions must be finite.")
        actions = np.clip(actions, self.action_space.low, self.action_space.high)
        if self.physics is not None:
            return self._step_physical(actions)
        speed, angle = actions[:, 0], actions[:, 1]
        move = self.flight_seconds * np.stack(
            (speed * np.cos(angle), speed * np.sin(angle)), axis=-1
        )
        proposed = self.uav_pos + move
        out_of_bounds = np.any((proposed < 0) | (proposed > self.map_size), axis=1)
        self.uav_pos = np.clip(proposed, 0, self.map_size)

        # Original geometric baseline; physics_config selects the link model.
        distance = np.linalg.norm(
            self.uav_pos[:, None, :] - self.poi_pos[None, :, :], axis=-1
        )
        active = self.energy > 0
        coverage = (distance <= self.cover_range) & active[:, None]
        covered_now = coverage.any(axis=0)
        self.current_cover_count = coverage.sum(axis=0).astype(np.float32)
        self.cover_count += covered_now.astype(np.float32)

        # Original simplified energy baseline.
        energy_step = (180.0 + 0.02 * speed**3) * self.flight_seconds
        self.energy = np.maximum(0.0, self.energy - energy_step * active)
        self.t += 1

        acs, fairness = self.get_final_metrics()
        # Shared objective; no expert trajectories or pre-training.
        team_reward = acs * fairness - 0.02 * float(out_of_bounds.mean())
        reward = np.full(self.uav_num, team_reward, dtype=np.float32)
        terminated = bool(np.all(self.energy <= 0))
        truncated = bool(self.t >= self.max_steps)
        return self._get_obs(), reward, terminated, truncated, self._info()

    def _step_physical(self, actions):
        slot = self.physics.transition(
            self.uav_pos, self.poi_pos, self.energy, actions[:, 0], actions[:, 1],
            map_size=self.map_size,
        )
        self.uav_pos = slot.positions.astype(np.float32)
        self.energy = slot.remaining_energy_j
        self.physics_diagnostics = slot.diagnostics
        success = slot.diagnostics["communication_success"]
        self.current_cover_count = success.sum(axis=0).astype(np.float32)
        self.cover_count += success.any(axis=0).astype(np.float32)
        self.t += 1
        acs, fairness = self.get_final_metrics()
        team_reward = acs * fairness - 0.02 * float(slot.out_of_bounds.mean())
        reward = np.full(self.uav_num, team_reward, dtype=np.float32)
        terminated = bool(np.all(self.energy <= 0))
        truncated = bool(self.t >= self.max_steps)
        return self._get_obs(), reward, terminated, truncated, self._info()

    def get_final_metrics(self) -> tuple[float, float]:
        rates = self.cover_count / max(self.t, 1)
        acs = float(rates.mean())
        denom = self.poi_num * float(np.square(rates).sum())
        fairness = float(rates.sum() ** 2 / denom) if denom > 0 else 0.0
        return acs, fairness

    def _info(self) -> dict:
        acs, fairness = self.get_final_metrics()
        return {
            "acs": acs, "fairness": fairness,
            **{name: value.copy() for name, value in self.physics_diagnostics.items()},
        }

    def _get_obs(self):
        scale = self.map_size
        own = np.column_stack(
            (
                self.energy / self.battery_joules,
                self.uav_pos / scale,
                np.full(self.uav_num, self.t / self.max_steps),
            )
        ).astype(np.float32)
        poi = np.column_stack(
            (
                self.poi_pos / scale,
                self.cover_count / max(self.t, 1),
                self.current_cover_count / self.uav_num,
            )
        ).astype(np.float32)
        neighbors = np.zeros((self.uav_num, self.uav_num - 1, 5), dtype=np.float32)
        for i in range(self.uav_num):
            other = np.arange(self.uav_num) != i
            delta = self.uav_pos[other] - self.uav_pos[i]
            distance = np.linalg.norm(delta, axis=1)
            neighbors[i, :, :2] = delta / scale
            neighbors[i, :, 2] = distance / scale
            neighbors[i, :, 3] = self.energy[other] / self.battery_joules
            neighbors[i, :, 4] = (distance <= self.comm_range) & (self.energy[other] > 0)
            if self.physics is not None and self.energy[i] <= 0:
                neighbors[i, :, 4] = 0
        return own, poi, neighbors


def make_env(cfg: dict) -> MultiUAVCoverageEnv:
    return MultiUAVCoverageEnv(**cfg)
