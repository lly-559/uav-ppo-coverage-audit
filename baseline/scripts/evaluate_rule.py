"""Evaluate the deterministic greedy rule without training or a checkpoint."""

from __future__ import annotations

import argparse
import copy
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import gymnasium
import numpy as np
import yaml

from envs.uav_coverage_env import make_env
from policies.greedy import greedy_actions
from scripts.evaluation_records import (
    TrajectoryRecorder, collect_provenance, evaluation_seeds, sha256_file,
    summarize_episodes,
)


def evaluate_rule(config: dict, episodes: int = 5, *, seeds=None, output_dir: str | None = None):
    """Use the same environment/seeds/record format as checkpoint evaluation.

Rules have no training seeds. Standard deviations describe scene variation.
Every requested output directory must be new to preserve existing results.
"""
    scene_seeds = evaluation_seeds(episodes, seeds)
    policy_type = config.get("policy", {}).get("type", "least_covered_nearest")
    if policy_type != "least_covered_nearest":
        raise ValueError("Only the least_covered_nearest rule is implemented.")
    output = Path(output_dir) if output_dir is not None else None
    if output is not None and output.exists():
        raise FileExistsError(f"Evaluation output directory already exists: {output}")
    env = make_env(config["env"])
    provenance = None
    if output is not None:
        output.mkdir(parents=True, exist_ok=False)
        provenance = collect_provenance({
            "python": platform.python_version(), "numpy": np.__version__,
            "gymnasium": gymnasium.__version__, "PyYAML": yaml.__version__,
        })

    rows = []
    for seed in scene_seeds:
        obs, _ = env.reset(seed=seed)
        trace = TrajectoryRecorder(seed, env.poi_pos) if output is not None else None
        if trace is not None:
            trace.append_state(env.uav_pos, env.energy, env.cover_count)
        done = False
        steps = 0
        while not done:
            action = greedy_actions(
                obs, map_size=env.map_size, max_speed=env.max_speed,
                flight_seconds=env.flight_seconds,
            )
            # Store the inverse of PPO's action conversion for comparable traces.
            normalized = np.empty_like(action)
            normalized[:, 0] = 2 * action[:, 0] / env.max_speed - 1
            normalized[:, 1] = action[:, 1] / np.pi
            obs, rewards, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            steps += 1
            if trace is not None:
                trace.append_step(normalized, action, rewards, info, terminated, truncated)
                trace.append_state(env.uav_pos, env.energy, env.cover_count)
        row = {
            "seed": seed, "acs": float(info["acs"]), "fairness": float(info["fairness"]),
            "steps": steps, "terminated": bool(terminated), "truncated": bool(truncated),
            "min_remaining_energy_j": float(env.energy.min()),
            "any_uav_depleted": bool(np.any(env.energy <= 0)),
        }
        if trace is not None:
            row["trajectory_file"] = f"trajectory_seed_{seed}.npz"
            trace.save(output / row["trajectory_file"])
            row["trajectory_sha256"] = sha256_file(output / row["trajectory_file"])
        rows.append(row)
    summary = summarize_episodes(rows)
    summary["dispersion_scope"] = "evaluation scenes for one deterministic rule; no training seeds"
    if output is not None:
        provenance["finished_utc"] = datetime.now(timezone.utc).isoformat()
        payload = {
            "schema_version": 1, "checkpoint": None, "training_config_from_checkpoint": None,
            "policy": {"type": policy_type, "trainable": False, "uses_neighbor_observations": False},
            "evaluation_config": copy.deepcopy(config),
            "evaluation": {
                "seeds": scene_seeds, "device": "cpu", "action_mode": "deterministic_rule",
                "max_steps": env.max_steps,
            },
            "episodes": rows, "summary": summary, "provenance": provenance,
            "trajectory_units": {
                "positions_m": "metres", "poi_positions_m": "metres", "energy_j": "joules",
                "normalized_actions": "unitless [-1,1]", "actions_m_s_rad": ["metres/second", "radians"],
                "coverage_count": "covered time slots per PoI",
                "link_rate_bps": "bits/second", "link_delay_seconds": "seconds; infinity means unusable link",
                "states": "reset state followed by the state after each action",
            },
        }
        with (output / "evaluation.json").open("x", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
    return {"acs": summary["acs_mean"], "fairness": summary["fairness_mean"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/physical_greedy.yaml")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--seeds", type=int, nargs="+", help="Distinct scene seeds; overrides --episodes.")
    parser.add_argument("--output-dir", help="New directory for evaluation.json and NPZ traces.")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    print(evaluate_rule(config, args.episodes, seeds=args.seeds, output_dir=args.output_dir))


if __name__ == "__main__":
    main()
