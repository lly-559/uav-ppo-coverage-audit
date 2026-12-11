"""Re-evaluate an E3 small-head policy before and after training on matched seeds."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import statistics
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

HERE = Path(__file__).resolve().parent
METRICS = ("acs", "fairness")


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def initialized(config, seed):
    """Match scripts/train.py through initialize_actor, preserving the sampling RNG."""
    import numpy as np
    import torch
    from agents import PPOAgent
    from envs.uav_coverage_env import make_env
    from policies.actor_initialization import initialize_actor, selected_actor_init_scale

    np.random.seed(seed)
    torch.manual_seed(seed)
    env = make_env(config["env"])
    model = config["model"]
    agent = PPOAgent(**config["agent"], emb_dim=model["emb_dim"],
                     extractor_type=model["extractor"], use_neighbors=model["use_neighbors"],
                     device="cpu")
    initialize_actor(agent, selected_actor_init_scale(config))
    return agent, env


def first_rollout(agent, env, seed):
    """Replay archive training episode 1 up to, but excluding, the first PPO update."""
    from policies.action_mapping import physical_actions

    obs, _ = env.reset(seed=seed)
    reward_sum = 0.0
    steps = 0
    while True:
        cmd, _, _ = agent.act(obs)
        action = physical_actions(cmd, env.max_speed, parameterization="cartesian")
        obs, reward, terminated, truncated, info = env.step(action)
        reward_sum += float(reward.mean())
        steps += 1
        if terminated or truncated:
            return {**{key: float(info[key]) for key in METRICS},
                    "reward_sum": reward_sum, "steps": steps}


def run_seed(spec):
    root, models, seed, protocol = spec
    sys.path.insert(0, str(root / "baseline"))
    import gymnasium
    import numpy as np
    import torch
    import yaml
    from scripts.evaluate import evaluate

    torch.set_num_threads(1)
    directory = models / f"cartesian_small_head-seed{seed}"
    final = directory / "model.pt"
    config = yaml.safe_load((directory / "config.yaml").read_text(encoding="utf-8"))
    saved = torch.load(final, map_location="cpu", weights_only=True)
    stable = ("env", "model", "agent", "seed")
    if any(config[key] != saved["config"][key] for key in stable):
        raise ValueError(f"Config/checkpoint mismatch for seed {seed}")
    if (config["seed"], config["train"]["episodes"], config["env"]["max_steps"],
        config["model"]["action_parameterization"], config["model"]["actor_init_scale"]) != (
            seed, 100, 256, "cartesian", 0.01):
        raise ValueError("Unexpected training seed, budget or action interface")

    witness = HERE / "server-small-head-init342.pt"
    reference = torch.load(witness, map_location="cpu", weights_only=True)
    if reference["training_steps"] != 0 or reference["initialization_seed"] != 342:
        raise ValueError("Incorrect initialization witness")
    agent, _ = initialized(config, 342)
    actual_state = agent.state_dict()
    witness_state = reference["state_dict"]
    if (actual_state.keys() != witness_state.keys()
            or any(not torch.equal(v, witness_state[k]) for k, v in actual_state.items())):
        raise ValueError("The local constructor does not reproduce the server witness tensors")

    agent, env = initialized(config, seed)
    # No update is applied in first_rollout, so its state remains the zero-step checkpoint.
    replay = first_rollout(agent, env, seed)
    training = [r for r in read_csv(root / "data/E3/training_curves.csv")
                if r["group"] == "cartesian_small_head" and int(r["training_seed"]) == seed
                and int(r["episode"]) == 1]
    if len(training) != 1 or replay["steps"] != int(training[0]["steps"]):
        raise ValueError("Missing or incomplete first episode")
    checks = {key: {"local": replay[key], "archive": float(training[0][key])}
              for key in (*METRICS, "reward_sum")}

    e3 = [r for r in read_csv(root / "data/E3/evaluation_scenes.csv")
          if r["kind"] == "trained" and r["group"] == "cartesian_small_head"
          and r["action_mode"] == "sampled" and int(r["training_seed"]) == seed]
    reference_rows = {(int(r["scene_seed"]), int(r["policy_seed"])): r for r in e3}
    expected = set(product(protocol["full_scene_seeds"], protocol["policy_seeds"]))
    if set(reference_rows) != expected or len(e3) != len(expected):
        raise ValueError("Archived E3 records are incomplete or duplicated")

    rows = []
    with tempfile.TemporaryDirectory() as temp:
        zero = Path(temp) / "zero.pt"
        torch.save({"state_dict": agent.state_dict(), "config": config}, zero)
        for scene, policy in sorted(expected):
            ev = dict(seeds=[scene], device="cpu", action_mode="sampled", policy_seed=policy)
            before = evaluate(config, str(zero), **ev)
            after = evaluate(config, str(final), **ev)
            archive = reference_rows[scene, policy]
            row = {"training_seed": seed, "scene_seed": scene, "policy_seed": policy,
                   "steps_per_stage": int(archive["steps"])}
            for key in METRICS:
                row[f"zero_{key}"] = before[key]
                row[f"final_{key}"] = after[key]
                row[f"delta_{key}"] = after[key] - before[key]
                row[f"archived_final_{key}"] = float(archive[key])
            rows.append(row)
            if len(rows) % 15 == 0:
                print(f"seed {seed}: {len(rows)}/{len(expected)} pairs", flush=True)
    audit = {"training_seed": seed, "final_checkpoint_sha256": sha256(final),
             "witness_sha256": sha256(witness), "matching_witness_tensors": len(witness_state),
             "training_episode_one_replay": checks,
             "runtime": {"python": platform.python_version(), "torch": str(torch.__version__),
                         "numpy": np.__version__, "gymnasium": gymnasium.__version__,
                         "yaml": yaml.__version__, "torch_threads": torch.get_num_threads(),
                         "platform": platform.system(), "device": "cpu"}}
    return rows, audit


def summarize(rows, protocol):
    models, summaries = [], []
    for label, scenes in (("primary_3", protocol["primary_scene_seeds"]),
                          ("full_20", protocol["full_scene_seeds"])):
        by_seed = []
        for seed in protocol["training_seeds"]:
            sub = [r for r in rows if r["training_seed"] == seed and r["scene_seed"] in scenes]
            if len(sub) != len(scenes) * len(protocol["policy_seeds"]):
                raise ValueError("Incomplete paired seed block")
            entry = {"scope": label, "training_seed": seed, "pairs": len(sub)}
            for key in METRICS:
                for stage in ("zero", "final", "delta"):
                    col = f"{stage}_{key}"
                    entry[col] = statistics.mean(r[col] for r in sub)
            by_seed.append(entry)
        models.extend(by_seed)
        for key in METRICS:
            one = {"scope": label, "metric": key, "seeds": len(by_seed),
                   "pairs": sum(r["pairs"] for r in by_seed)}
            for stage in ("zero", "final", "delta"):
                values = [r[f"{stage}_{key}"] for r in by_seed]
                one[f"{stage}_mean"] = statistics.mean(values)
                one[f"{stage}_sd"] = statistics.stdev(values)
            summaries.append(one)
    return models, summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE.parents[1], help="companion archive root")
    parser.add_argument("--models", type=Path, help="defaults to assets/models under root")
    parser.add_argument("--out", required=True, type=Path, help="new output directory")
    parser.add_argument("--workers", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    root = args.root.resolve()
    models = (args.models or root / "assets/models").resolve()
    protocol = json.loads((HERE / "protocol.json").read_text(encoding="utf-8"))
    if args.out.exists():
        parser.error("choose a new output directory")
    specs = [(root, models, s, protocol) for s in protocol["training_seeds"]]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        outputs = list(pool.map(run_seed, specs))
    rows = [row for block, _ in outputs for row in block]
    audits = [audit for _, audit in outputs]
    per_seed, summary = summarize(rows, protocol)
    replay = {}
    for key in METRICS:
        errors = [abs(r[f"final_{key}"] - r[f"archived_final_{key}"]) for r in rows]
        replay[key] = {"max_absolute_error": max(errors), "mean_absolute_error": statistics.mean(errors),
                       "exact_matches": errors.count(0.0), "checked": len(errors)}
    args.out.mkdir(parents=True, exist_ok=False)
    write_csv(args.out / "pairs.csv", rows)
    write_csv(args.out / "replicates.csv", per_seed)
    write_csv(args.out / "summary.csv", summary)
    audit = {"new_evaluation_episodes": 2 * len(rows), "training_episodes_replayed_for_audit": len(audits),
             "new_training_updates": 0, "source_final_replay": replay, "by_training_seed": audits}
    (args.out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(replay), flush=True)


if __name__ == "__main__":
    main()
