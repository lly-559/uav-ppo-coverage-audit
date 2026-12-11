"""Minimal no-pretraining training entry point: python -m scripts.train."""

from __future__ import annotations

import argparse
import platform
import time
from contextlib import nullcontext
from pathlib import Path

import gymnasium
import numpy as np
import torch
import yaml

from agents import PPOAgent
from envs.uav_coverage_env import make_env
from policies.action_mapping import physical_actions, selected_parameterization
from policies.actor_initialization import initialize_actor, selected_actor_init_scale
from scripts.evaluation_records import collect_provenance
from scripts.training_records import TrainingRecorder, effective_training_config


def train(config: dict, episodes: int | None = None, steps: int | None = None,
          output: str | None = None, device: str = "cpu", *,
          seed: int | None = None, output_dir: str | None = None) -> dict:
    """Train from random weights; optionally record to a new result directory.

    Existing checkpoints are rejected even for the original output interface.
    CLI overrides are saved as the effective configuration without mutating config.
    """
    effective, directory = effective_training_config(
        config, episodes=episodes, steps=steps, seed=seed, output=output, output_dir=output_dir,
    )
    parameterization = selected_parameterization(effective)
    actor_init_scale = selected_actor_init_scale(effective)
    started = time.perf_counter()
    provenance = collect_provenance({
        "python": platform.python_version(), "numpy": np.__version__,
        "torch": str(torch.__version__), "gymnasium": gymnasium.__version__,
        "PyYAML": yaml.__version__, "torch_cuda_build": torch.version.cuda,
        "torch_num_threads": torch.get_num_threads(),
    }) if directory is not None else None
    master_seed = effective["seed"]
    np.random.seed(master_seed)
    torch.manual_seed(master_seed)
    env = make_env(effective["env"])
    agent = PPOAgent(
        **effective["agent"],
        emb_dim=effective["model"]["emb_dim"],
        extractor_type=effective["model"]["extractor"],
        use_neighbors=effective["model"]["use_neighbors"],
        device=device,
    )
    initialize_actor(agent, actor_init_scale)
    recorder = TrainingRecorder(directory, config, effective, provenance) if directory is not None else None
    last_info = {}
    environment_steps = 0
    with recorder if recorder is not None else nullcontext():
        for episode in range(effective["train"]["episodes"]):
            scene_seed = master_seed + episode
            obs, _ = env.reset(seed=scene_seed)
            trajectory = []
            done = False
            while not done:
                normalized, logp, value = agent.act(obs)
                physical = physical_actions(normalized, env.max_speed,
                                            parameterization=parameterization)
                next_obs, rewards, terminated, truncated, info = env.step(physical)
                done = terminated or truncated
                trajectory.append({
                    "obs": obs,
                    "action": normalized,
                    "log_prob": logp,
                    "value": value,
                    "reward": float(rewards.mean()),
                    "done": done,
                })
                obs = next_obs
            losses = agent.update(trajectory)
            last_info = {**info, **losses}
            environment_steps += len(trajectory)
            if recorder is not None:
                recorder.append({
                    "episode": episode + 1, "scene_seed": scene_seed,
                    "steps": len(trajectory), "environment_steps": environment_steps,
                    "agent_samples": environment_steps * env.uav_num,
                    "acs": float(info["acs"]), "fairness": float(info["fairness"]),
                    "reward_sum": sum(row["reward"] for row in trajectory),
                    "policy_loss": float(losses["policy_loss"]),
                    "value_loss": float(losses["value_loss"]),
                    "min_remaining_energy_j": float(env.energy.min()),
                    "depleted_uavs": int(np.count_nonzero(env.energy <= 0)),
                    "terminated": bool(terminated), "truncated": bool(truncated),
                    "elapsed_seconds": time.perf_counter() - started,
                })
            print(
                f"episode={episode + 1} acs={info['acs']:.3f} "
                f"fairness={info['fairness']:.3f} steps={len(trajectory)}",
                flush=True,
            )

    checkpoint = Path(effective["train"]["checkpoint"])
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation also protects against another run creating the target
    # after the initial preflight check.
    with checkpoint.open("xb") as handle:
        torch.save({"state_dict": agent.state_dict(), "config": effective}, handle)
    if recorder is not None:
        actual_device = next(agent.parameters()).device
        if actual_device.type == "cuda":
            torch.cuda.synchronize(actual_device)
        recorder.finish(
            device=str(actual_device),
            hardware={
                "machine": platform.machine(), "platform": platform.platform(),
                "processor": platform.processor(),
                "cuda_device_name": torch.cuda.get_device_name(actual_device) if actual_device.type == "cuda" else None,
            },
            duration_seconds=time.perf_counter() - started,
        )
    print(f"saved={checkpoint}")
    return last_info


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--episodes", type=int)
    parser.add_argument("--steps", type=int, help="Short smoke-test horizon.")
    parser.add_argument("--seed", type=int, help="Override the training master seed.")
    outputs = parser.add_mutually_exclusive_group()
    outputs.add_argument("--output", help="New checkpoint path (without episode records).")
    outputs.add_argument("--output-dir", help="New directory for model.pt, config.yaml, training.csv and training.json.")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    train(config, args.episodes, args.steps, args.output, args.device,
          seed=args.seed, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
