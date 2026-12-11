"""NumPy-only recording utilities for one frozen policy's evaluation scenes.

Scene dispersion here does not estimate variation across training seeds.
NPZ traces allow infinite delay for unusable links and require no pickle.
"""

from __future__ import annotations

import hashlib
import numbers
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def evaluation_seeds(episodes, seeds=None):
    if seeds is None:
        if isinstance(episodes, bool) or not isinstance(episodes, numbers.Integral) or episodes < 1:
            raise ValueError("episodes must be a positive integer.")
        return list(range(10000, 10000 + int(episodes)))
    try:
        supplied = list(seeds)
    except TypeError as exc:
        raise ValueError("seeds must be a nonempty sequence of distinct nonnegative integers.") from exc
    if not supplied or any(
        isinstance(seed, bool) or not isinstance(seed, numbers.Integral) or seed < 0
        for seed in supplied
    ):
        raise ValueError("seeds must be a nonempty sequence of distinct nonnegative integers.")
    result = [int(seed) for seed in supplied]
    if len(set(result)) != len(result):
        raise ValueError("Duplicate scene seeds would count the same scene more than once.")
    return result


def summarize_episodes(rows):
    if not rows:
        raise ValueError("At least one evaluation scene is required.")
    scores = np.array([[row["acs"], row["fairness"]] for row in rows], dtype=np.float64)
    if not np.isfinite(scores).all():
        raise ValueError("Evaluation metrics must be finite.")
    means = scores.mean(axis=0)
    std = scores.std(axis=0, ddof=1) if len(rows) > 1 else None
    return {
        "episode_count": len(rows), "std_ddof": 1,
        "acs_mean": float(means[0]), "fairness_mean": float(means[1]),
        "acs_std": float(std[0]) if std is not None else None,
        "fairness_std": float(std[1]) if std is not None else None,
        "dispersion_scope": "evaluation scenes for one checkpoint, not independent training seeds",
    }


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_provenance(versions):
    repo = Path(__file__).resolve().parents[1]
    git = {"commit": None, "dirty": None, "status": None}
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, stderr=subprocess.DEVNULL,
            text=True, timeout=10,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=repo, stderr=subprocess.DEVNULL,
            text=True, timeout=10,
        )
        git = {"commit": commit, "dirty": bool(status.strip()), "status": status}
    except (OSError, subprocess.SubprocessError):
        # An unavailable Git command cannot establish that a checkout is clean.
        pass
    source_files = (
        "agents/ppo_agent.py", "extractors/hierarchical_extractor.py",
        "transformers/cross_attention_block.py", "envs/uav_coverage_env.py",
        "physics/channel.py", "physics/energy.py", "physics/coverage.py",
        "scripts/train.py", "scripts/evaluate.py", "scripts/evaluation_records.py",
        "policies/greedy.py", "scripts/evaluate_rule.py", "scripts/training_records.py",
        "policies/action_mapping.py", "policies/actor_initialization.py",
    )
    return {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "git": git, "versions": dict(versions),
        "invocation": list(sys.argv), "working_directory": str(Path.cwd()),
        "source_sha256": {
            name: sha256_file(repo / name) for name in source_files if (repo / name).is_file()
        },
    }


class TrajectoryRecorder:
    """Copy state/action arrays so later environment mutations cannot alter them."""

    diagnostic_keys = (
        "physical_coverage", "communication_success", "link_rate_bps",
        "link_delay_seconds", "flight_energy_j", "hover_service_energy_j",
        "neighbor_energy_j", "control_energy_j", "energy_step_j",
    )

    def __init__(self, seed, poi_positions):
        self.seed = int(seed)
        self.poi_positions = np.array(poi_positions, copy=True)
        self.states = {"positions_m": [], "energy_j": [], "coverage_count": []}
        self.steps = {
            "normalized_actions": [], "actions_m_s_rad": [], "rewards": [],
            "acs_fairness": [], "terminated": [], "truncated": [],
        }

    def append_state(self, positions, energy, coverage_count):
        for name, value in zip(self.states, (positions, energy, coverage_count)):
            self.states[name].append(np.array(value, copy=True))

    def append_step(self, normalized, actions, rewards, info, terminated, truncated):
        values = {
            "normalized_actions": normalized, "actions_m_s_rad": actions,
            "rewards": rewards, "acs_fairness": [info["acs"], info["fairness"]],
            "terminated": bool(terminated), "truncated": bool(truncated),
        }
        # Legacy geometry has no communication diagnostics; do not invent them.
        values.update({name: info[name] for name in self.diagnostic_keys if name in info})
        for name, value in values.items():
            self.steps.setdefault(name, []).append(np.array(value, copy=True))

    def save(self, path):
        step_count = len(self.steps["normalized_actions"])
        if step_count < 1 or any(len(values) != step_count + 1 for values in self.states.values()):
            raise ValueError("A trace needs its reset state plus one state per action.")
        if any(len(values) != step_count for values in self.steps.values()):
            raise ValueError("Every recorded diagnostic must have one entry per step.")
        arrays = {name: np.stack(values) for name, values in {**self.states, **self.steps}.items()}
        arrays.update(seed=np.asarray(self.seed, dtype=np.int64), poi_positions_m=self.poi_positions)
        with Path(path).open("xb") as handle:
            np.savez_compressed(handle, **arrays)
