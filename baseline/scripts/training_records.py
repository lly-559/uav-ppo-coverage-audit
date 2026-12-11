"""Effective training configuration and full-precision episode records.

A completed training.json is written only after a checkpoint is saved.
Interrupted runs may retain config.yaml and a partial training.csv.
"""

from __future__ import annotations

import copy
import csv
import json
import math
import numbers
from datetime import datetime, timezone
from pathlib import Path

import yaml

from scripts.evaluation_records import sha256_file


def _integer(value, name, minimum):
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}.")
    return int(value)


def effective_training_config(config, *, episodes=None, steps=None, seed=None,
                              output=None, output_dir=None):
    """Validate overrides and copy the caller's configuration before any writes."""
    if output is not None and output_dir is not None:
        raise ValueError("Choose output or output_dir, not both.")
    effective = copy.deepcopy(config)
    effective["seed"] = _integer(config.get("seed", 42) if seed is None else seed, "seed", 0)
    if effective["seed"] >= 2**32:
        raise ValueError("seed must be below 2**32 for NumPy's global RNG.")
    effective["train"]["episodes"] = _integer(
        config["train"]["episodes"] if episodes is None else episodes, "episodes", 1,
    )
    effective["env"]["max_steps"] = _integer(
        config["env"]["max_steps"] if steps is None else steps, "steps", 1,
    )
    effective["model"].setdefault("extractor", "mean")
    effective["model"].setdefault("use_neighbors", True)
    directory = Path(output_dir).resolve() if output_dir is not None else None
    if directory is not None:
        if directory.exists():
            raise FileExistsError(f"Training output directory already exists: {directory}")
        checkpoint = directory / "model.pt"
    else:
        checkpoint = Path(output if output is not None else config["train"]["checkpoint"]).resolve()
    if checkpoint.exists():
        raise FileExistsError(f"Checkpoint already exists: {checkpoint}")
    effective["train"]["checkpoint"] = str(checkpoint)
    return effective, directory


class TrainingRecorder:
    fields = (
        "episode", "scene_seed", "steps", "environment_steps", "agent_samples",
        "acs", "fairness", "reward_sum", "policy_loss", "value_loss",
        "min_remaining_energy_j", "depleted_uavs", "terminated", "truncated",
        "elapsed_seconds",
    )
    finite_fields = (
        "acs", "fairness", "reward_sum", "policy_loss", "value_loss",
        "min_remaining_energy_j", "elapsed_seconds",
    )

    def __init__(self, directory, requested_config, effective_config, provenance):
        self.directory = Path(directory)
        self.requested_config = copy.deepcopy(requested_config)
        self.effective_config = copy.deepcopy(effective_config)
        self.provenance = provenance
        self.rows = []
        self.handle = None

    def __enter__(self):
        self.directory.mkdir(parents=True, exist_ok=False)
        with (self.directory / "config.yaml").open("x", encoding="utf-8") as handle:
            yaml.safe_dump(self.effective_config, handle, sort_keys=False)
        self.handle = (self.directory / "training.csv").open("x", encoding="utf-8", newline="")
        self.writer = csv.DictWriter(self.handle, fieldnames=self.fields)
        self.writer.writeheader()
        self.handle.flush()
        return self

    def append(self, row):
        if not all(math.isfinite(row[name]) for name in self.finite_fields):
            raise ValueError("Training metrics and losses must be finite.")
        self.writer.writerow(row)
        self.handle.flush()
        self.rows.append(dict(row))

    def __exit__(self, exc_type, exc_value, traceback):
        if self.handle is not None:
            self.handle.close()

    def finish(self, *, device, hardware, duration_seconds):
        """Hash closed files and describe only successfully completed training."""
        if not self.rows or self.handle is None or not self.handle.closed:
            raise ValueError("Close a nonempty training curve before finalizing records.")
        checkpoint = Path(self.effective_config["train"]["checkpoint"])
        self.provenance["finished_utc"] = datetime.now(timezone.utc).isoformat()
        payload = {
            "schema_version": 1, "status": "completed",
            "requested_config": self.requested_config,
            "effective_config": self.effective_config,
            "training": {
                "master_seed": self.effective_config["seed"],
                "environment_seeds": [row["scene_seed"] for row in self.rows],
                "episodes": len(self.rows),
                "environment_steps": self.rows[-1]["environment_steps"],
                "agent_samples": self.rows[-1]["agent_samples"],
                "initialization": "random", "action_mode": "sampled",
                "device": device, "hardware": hardware,
                "duration_seconds": duration_seconds,
            },
            "checkpoint": {"path": str(checkpoint), "sha256": sha256_file(checkpoint)},
            "configuration": {"file": "config.yaml", "sha256": sha256_file(self.directory / "config.yaml")},
            "curve": {"file": "training.csv", "sha256": sha256_file(self.directory / "training.csv")},
            "episodes": self.rows, "provenance": self.provenance,
            "metric_notes": {
                "reward_sum": "sum of per-step shared team rewards; not multiplied by UAV count",
                "environment_steps": "cumulative environment time steps",
                "agent_samples": "cumulative environment time steps multiplied by UAV count",
                "policy_loss": "loss reported by the final PPO update epoch for this episode",
                "value_loss": "loss reported by the final PPO update epoch for this episode",
                "elapsed_seconds": "wall time since training started",
            },
        }
        with (self.directory / "training.json").open("x", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
