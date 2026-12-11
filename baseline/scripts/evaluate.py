"""Evaluate a checkpoint, optionally saving per-scene metrics and trajectories."""

from __future__ import annotations

import argparse
import copy
import json
import numbers
import platform
from datetime import datetime, timezone
from pathlib import Path

import gymnasium
import numpy as np
import torch
import yaml

from agents import PPOAgent
from envs.uav_coverage_env import make_env
from policies.action_mapping import physical_actions, check_checkpoint_parameterization
from policies.actor_initialization import check_checkpoint_actor_init_scale
from scripts.evaluation_records import (
    TrajectoryRecorder, collect_provenance, evaluation_seeds, sha256_file,
    summarize_episodes,
)


def evaluate(config: dict, checkpoint: str, episodes: int = 5, device: str = "cpu",
             *, seeds=None, output_dir: str | None = None,
             action_mode: str = "deterministic", policy_seed: int | None = None):
    """Keep the original two-mean return value; save details only when requested.

    Explicit seeds take precedence over episodes. A single scene has no
    estimable sample standard deviation. Every output directory must be new.
    Sampled actions require a separate policy seed. Their random stream is
    keyed by scene identity, and the caller's Torch RNG state is restored.
    """
    if not isinstance(action_mode, str) or action_mode not in ("deterministic", "sampled"):
        raise ValueError("action_mode must be 'deterministic' or 'sampled'.")
    if action_mode == "sampled":
        if (isinstance(policy_seed, bool) or not isinstance(policy_seed, numbers.Integral)
                or policy_seed < 0):
            raise ValueError("Sampled evaluation requires a nonnegative integer policy_seed.")
        policy_seed = int(policy_seed)
    elif policy_seed is not None:
        raise ValueError("policy_seed is only used with sampled actions.")
    scene_seeds = evaluation_seeds(episodes, seeds)
    output = Path(output_dir) if output_dir is not None else None
    if output is not None and output.exists():
        raise FileExistsError(f"Evaluation output directory already exists: {output}")

    target_device = torch.device(device)
    rng_devices = []
    if action_mode == "sampled" and target_device.type == "cuda":
        rng_devices = [target_device.index if target_device.index is not None
                       else torch.cuda.current_device()]
    # Include construction: it randomly initializes parameters before loading
    # the frozen checkpoint, and must not consume the caller's sampling stream.
    with torch.random.fork_rng(devices=rng_devices, enabled=action_mode == "sampled"):
        return _evaluate_scenes(
            config, checkpoint, scene_seeds, device, output, action_mode, policy_seed,
        )


def _evaluate_scenes(config, checkpoint, scene_seeds, device, output, action_mode, policy_seed):
    env = make_env(config["env"])
    agent = PPOAgent(
        **config["agent"],
        emb_dim=config["model"]["emb_dim"],
        extractor_type=config["model"].get("extractor", "mean"),
        use_neighbors=config["model"].get("use_neighbors", True),
        device=device,
    )
    checkpoint_sha256 = sha256_file(checkpoint) if output is not None else None
    saved = torch.load(checkpoint, map_location=device, weights_only=True)
    parameterization = check_checkpoint_parameterization(config, saved.get("config"))
    actor_init_scale = check_checkpoint_actor_init_scale(config, saved.get("config"))
    agent.load_state_dict(saved["state_dict"])
    agent.eval()

    provenance = None
    if output is not None:
        output.mkdir(parents=True, exist_ok=False)
        provenance = collect_provenance({
            "python": platform.python_version(), "numpy": np.__version__,
            "torch": str(torch.__version__), "gymnasium": gymnasium.__version__,
            "PyYAML": yaml.__version__, "torch_cuda_build": torch.version.cuda,
            "torch_num_threads": torch.get_num_threads(),
        })
    rows = []
    with torch.no_grad():
        for seed in scene_seeds:
            sampling_seed = None
            if action_mode == "sampled":
                sampling_seed = int(np.random.SeedSequence([policy_seed, seed]).generate_state(
                    1, dtype=np.uint64,
                )[0])
                torch.random.default_generator.manual_seed(sampling_seed)
                if agent.device.type == "cuda":
                    # Seed only the selected GPU; torch.manual_seed() would
                    # also change generators on other GPUs in this process.
                    with torch.cuda.device(agent.device):
                        torch.cuda.manual_seed(sampling_seed)
            obs, _ = env.reset(seed=seed)
            trace = TrajectoryRecorder(seed, env.poi_pos) if output is not None else None
            if trace is not None:
                trace.append_state(env.uav_pos, env.energy, env.cover_count)
            done = False
            steps = 0
            while not done:
                normalized, _, _ = agent.act(obs, deterministic=action_mode == "deterministic")
                action = physical_actions(normalized, env.max_speed,
                                          parameterization=parameterization)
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
            if sampling_seed is not None:
                row["sampling_seed"] = sampling_seed
            if trace is not None:
                row["trajectory_file"] = f"trajectory_seed_{seed}.npz"
                trace.save(output / row["trajectory_file"])
                row["trajectory_sha256"] = sha256_file(output / row["trajectory_file"])
            rows.append(row)
    summary = summarize_episodes(rows)
    if output is not None:
        provenance["finished_utc"] = datetime.now(timezone.utc).isoformat()
        payload = {
            "schema_version": 1,
            "action_parameterization": parameterization,
            "actor_init_scale": actor_init_scale,
            "checkpoint": {"path": str(Path(checkpoint).resolve()), "sha256": checkpoint_sha256},
            "evaluation_config": copy.deepcopy(config),
            "training_config_from_checkpoint": saved.get("config"),
            "evaluation": {
                "seeds": scene_seeds, "device": str(agent.device),
                "action_mode": action_mode, "max_steps": env.max_steps,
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
        if action_mode == "sampled":
            payload["evaluation"].update(
                policy_seed=policy_seed,
                sampling_seed_derivation=(
                    "numpy.SeedSequence([policy_seed, scene_seed])"
                    ".generate_state(1, dtype=uint64)[0]"
                ),
            )
        with (output / "evaluation.json").open("x", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
    return {"acs": summary["acs_mean"], "fairness": summary["fairness_mean"]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--checkpoint", default="runs/starter.pt")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seeds", type=int, nargs="+", help="Distinct scene seeds; overrides --episodes.")
    parser.add_argument("--output-dir", help="New directory for evaluation.json and NPZ traces.")
    parser.add_argument("--action-mode", choices=("deterministic", "sampled"),
                        default="deterministic", help="Use the Gaussian mean or sample actions.")
    parser.add_argument("--policy-seed", type=int,
                        help="Required for sampled actions; separate from scene seeds.")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    print(evaluate(
        config, args.checkpoint, args.episodes, args.device,
        seeds=args.seeds, output_dir=args.output_dir,
        action_mode=args.action_mode, policy_seed=args.policy_seed,
    ))


if __name__ == "__main__":
    main()
