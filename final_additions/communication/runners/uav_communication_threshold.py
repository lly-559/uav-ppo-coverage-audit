"""Frozen-policy communication-delay sensitivity experiment under ~/Lly."""
from __future__ import annotations

import argparse
import copy
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

LLY = Path("/home/uav4090/Lly")
BASE = LLY / "task2-eval-20261103-LaEPkI"
CODE = BASE / "action-opt-20261103/actor-init-20261103-v2/code"
CHECKPOINTS = {
    ("attention", 42): LLY / "formal-attention-seed42-1c23235-voqbDI/train/model.pt",
    ("attention", 142): LLY / "formal-attention-seed142-1c23235-YQFOBG/train/model.pt",
    ("attention", 242): LLY / "formal-attention-seed242-1c23235-DkfHoL/train/model.pt",
    ("mean", 42): LLY / "formal-mean-seed42-1c23235-JgtTaE/train/model.pt",
    ("mean", 142): LLY / "formal-mean-seed142-1c23235-NI4hqT/train/model.pt",
    ("mean", 242): LLY / "formal-mean-seed242-1c23235-O87F43/train/model.pt",
}
PILOT_DIRS = [
    BASE / "formal-HbdVsA/run/jobs",
    BASE / "action-opt-20261103/actor-init-20261103-v2/formal-YqCGb6/run/evaluation/jobs",
]
METRICS = (
    "acs", "fairness", "ever_served_poi_fraction", "failed_geometric_link_fraction",
    "delay_rejected_finite_candidate_fraction", "boundary_uav_step_fraction",
    "mean_energy_used_j_per_uav", "delay_p50_ms", "delay_p90_ms",
)


def confined(path):
    path = Path(path).resolve()
    if LLY.is_symlink() or LLY.resolve() != LLY or not path.is_relative_to(LLY):
        raise ValueError("The experiment path must resolve inside /home/uav4090/Lly")
    return path


def save_json(path, payload):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def pilot_files(directory):
    paths = sorted(directory.glob("trajectory_seed_*.npz"))
    if not paths:
        paths = sorted(directory.glob("uniform_random-*/evaluation/trajectory_seed_*.npz"))
    if not paths:
        paths = sorted(directory.glob("trained-attention-*-sampled-*/evaluation/trajectory_seed_*.npz"))
    return paths


def pilot(np, directory, baseline_seconds):
    paths = pilot_files(directory)
    samples = []
    for path in paths:
        with np.load(path, allow_pickle=False) as trace:
            delay = trace["link_delay_seconds"]
            geometric = trace["physical_coverage"].astype(bool)
            samples.append(delay[geometric & np.isfinite(delay)])
    if not samples or not any(values.size for values in samples):
        raise ValueError("The pilot directory has no finite candidate-link delay samples")
    delays = np.concatenate(samples)
    probabilities = [0.10, 0.50, 0.90, 0.99]
    values = np.quantile(delays, probabilities)
    thresholds = sorted(set(float(value) for value in values) | {baseline_seconds})
    return {
        "kind": "threshold_calibration_from_historical_trajectories",
        "directory": str(directory), "scene_count": len(paths), "candidate_link_samples": int(delays.size),
        "trajectory_files": [str(path) for path in paths],
        "percentiles_ms": {str(int(p * 100)): float(v * 1000) for p, v in zip(probabilities, values)},
        "baseline_threshold_ms": baseline_seconds * 1000,
        "baseline_candidate_link_pass_fraction": float((delays < baseline_seconds).mean()),
        "selected_thresholds_seconds": thresholds,
        "note": "Link quantiles set experimental operating points. They are not independent statistical replicates.",
    }


def rollout(np, torch, make_env, greedy_actions, agent, config, kind, replicate, policy_seed, scene, threshold, trace_path, save_traces):
    settings = copy.deepcopy(config["env"])
    settings["physics_config"]["channel"]["delay_threshold_seconds"] = threshold
    env = make_env(settings)
    obs, _ = env.reset(seed=scene)
    sampling_seed = int(np.random.SeedSequence([policy_seed, scene]).generate_state(1, dtype=np.uint64)[0])
    torch.random.default_generator.manual_seed(sampling_seed)
    random = np.random.default_rng(sampling_seed)
    states = {"positions_m": [env.uav_pos.copy()], "energy_j": [env.energy.copy()], "coverage_count": [env.cover_count.copy()]}
    steps = {key: [] for key in ("actions_m_s_rad", "physical_coverage", "communication_success", "link_delay_seconds", "link_rate_bps")}
    done = False
    with torch.no_grad():
        while not done:
            if kind in ("attention_sampled", "mean_sampled"):
                normalized, _, _ = agent.act(obs, deterministic=False)
                action = agent.physical_actions(normalized, env.max_speed)
            elif kind == "uniform_random":
                normalized = random.uniform(-1, 1, size=(env.uav_num, 2)).astype(np.float32)
                action = np.column_stack(((normalized[:, 0] + 1) * 0.5 * env.max_speed, normalized[:, 1] * np.pi)).astype(np.float32)
            else:
                action = greedy_actions(obs, map_size=env.map_size, max_speed=env.max_speed, flight_seconds=env.flight_seconds)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            steps["actions_m_s_rad"].append(action.copy())
            for key in ("physical_coverage", "communication_success", "link_delay_seconds", "link_rate_bps"):
                steps[key].append(info[key].copy())
            states["positions_m"].append(env.uav_pos.copy())
            states["energy_j"].append(env.energy.copy())
            states["coverage_count"].append(env.cover_count.copy())
    arrays = {key: np.stack(values) for key, values in {**states, **steps}.items()}
    arrays.update(poi_positions_m=env.poi_pos.copy(), scene_seed=np.asarray(scene), threshold_seconds=np.asarray(threshold))
    if save_traces:
        np.savez_compressed(trace_path, **arrays)
    geometric = arrays["physical_coverage"].astype(bool)
    success = arrays["communication_success"].astype(bool)
    delay = arrays["link_delay_seconds"]
    finite_candidates = geometric & np.isfinite(delay)
    finite_delays = delay[finite_candidates]
    geometric_count = int(geometric.sum())
    success_count = int(success.sum())
    finite_count = int(finite_candidates.sum())
    delay_rejected_count = int((finite_delays >= threshold).sum())
    acs, fairness = env.get_final_metrics()
    positions = arrays["positions_m"][1:]
    boundary = ((positions <= 1e-4) | (positions >= env.map_size - 1e-4)).any(axis=-1)
    quantiles = np.quantile(finite_delays, [0.5, 0.9]) * 1000 if finite_delays.size else [None, None]
    return {
        "group": kind, "replicate": replicate, "policy_seed": policy_seed,
        "scene_seed": scene, "sampling_seed": sampling_seed,
        "threshold_seconds": threshold, "threshold_ms": threshold * 1000,
        "acs": acs, "fairness": fairness,
        "ever_served_poi_fraction": float((env.cover_count > 0).mean()),
        "geometric_link_count": geometric_count,
        "finite_candidate_link_count": finite_count,
        "successful_link_count": success_count,
        "delay_rejected_finite_link_count": delay_rejected_count,
        "failed_geometric_link_fraction": float((geometric & ~success).sum() / geometric_count) if geometric_count else None,
        "delay_rejected_finite_candidate_fraction": delay_rejected_count / finite_count if finite_count else None,
        "boundary_uav_step_fraction": float(boundary.mean()),
        "mean_energy_used_j_per_uav": float((env.battery_joules - env.energy).mean()),
        "delay_p50_ms": None if quantiles[0] is None else float(quantiles[0]),
        "delay_p90_ms": None if quantiles[1] is None else float(quantiles[1]),
        "steps": env.t, "min_remaining_energy_j": float(env.energy.min()),
        "terminated": bool(terminated), "truncated": bool(truncated),
        "trajectory_file": str(trace_path.relative_to(trace_path.parents[1])) if save_traces else "",
    }


def aggregate(np, rows):
    summaries = []
    for group in sorted({row["group"] for row in rows}):
        for threshold in sorted({row["threshold_seconds"] for row in rows}):
            selected = [row for row in rows if row["group"] == group and row["threshold_seconds"] == threshold]
            replicates = sorted({row["replicate"] for row in selected})
            record = {"group": group, "threshold_seconds": threshold, "threshold_ms": threshold * 1000,
                      "episode_count": len(selected), "independent_replicates": len(replicates),
                      "dispersion_scope": "scene variation" if group == "greedy" else "replicate means after averaging scenes"}
            for metric in METRICS:
                if group == "greedy":
                    values = [row[metric] for row in selected if row[metric] is not None]
                else:
                    replicate_values = [[row[metric] for row in selected if row["replicate"] == replicate and row[metric] is not None]
                                        for replicate in replicates]
                    values = [float(np.mean(group_values)) for group_values in replicate_values if group_values]
                record[metric + "_mean"] = float(np.mean(values)) if values else None
                record[metric + "_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
                record[metric + "_valid_units"] = len(values)
            summaries.append(record)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--code-root", default=str(CODE))
    parser.add_argument("--pilot-dir")
    parser.add_argument("--threshold-ms", type=float, nargs="+")
    parser.add_argument("--scenes", type=int, nargs="+", default=list(range(11000, 11010)))
    parser.add_argument("--policy-seeds", type=int, nargs="+", default=[20012, 20013, 20014])
    parser.add_argument("--pilot-only", action="store_true")
    parser.add_argument("--save-traces", action="store_true", help="Also save per-episode NPZ arrays")
    args = parser.parse_args()
    output = confined(args.output)
    code = confined(args.code_root)
    output.mkdir(parents=True, exist_ok=False)
    runtime = output / "runtime"
    runtime.mkdir()
    for name in ("TMPDIR", "TMP", "TEMP", "XDG_CACHE_HOME", "TORCH_HOME"):
        os.environ[name] = str(runtime)
    sys.path.insert(0, str(code))
    import numpy as np
    import torch
    from agents import PPOAgent
    from envs.uav_coverage_env import make_env
    from policies.greedy import greedy_actions

    torch.set_num_threads(1)
    saved_models = {key: torch.load(confined(path), map_location="cpu", weights_only=True) for key, path in CHECKPOINTS.items()}
    config = copy.deepcopy(saved_models[("attention", 42)]["config"])
    baseline = float(config["env"]["physics_config"]["channel"]["delay_threshold_seconds"])
    directories = [confined(args.pilot_dir)] if args.pilot_dir else [confined(path) for path in PILOT_DIRS]
    directory = next((path for path in directories if pilot_files(path)), None)
    if directory is None:
        raise FileNotFoundError("The historical uniform-random trajectory directory is unavailable")
    calibration = pilot(np, directory, baseline)
    thresholds = sorted(set(value / 1000 for value in args.threshold_ms)) if args.threshold_ms else calibration["selected_thresholds_seconds"]
    if any(not np.isfinite(value) or value <= 0 for value in thresholds):
        raise ValueError("Thresholds must be finite positive milliseconds")
    if len(args.scenes) != len(set(args.scenes)) or any(seed < 0 for seed in args.scenes):
        raise ValueError("Scene seeds must be distinct nonnegative integers")
    if len(args.policy_seeds) != len(set(args.policy_seeds)) or any(seed < 0 for seed in args.policy_seeds):
        raise ValueError("Policy seeds must be distinct nonnegative integers")
    for key, saved in saved_models.items():
        if saved["config"]["env"] != config["env"]:
            raise ValueError(f"The checkpoint {key} uses a different baseline physical environment")
    traces = output / "trajectories"
    traces.mkdir()
    save_json(output / "pilot.json", calibration)
    total = len(thresholds) * len(args.scenes) * (len(CHECKPOINTS) * len(args.policy_seeds) + len(args.policy_seeds) + 1)
    protocol = {
        "experiment": "frozen_mean_attention_communication_delay_threshold_sensitivity",
        "created_utc": datetime.now(timezone.utc).isoformat(), "code_root": str(code),
        "checkpoints": {f"{key[0]}-seed{key[1]}": str(path) for key, path in CHECKPOINTS.items()},
        "baseline_config": config, "thresholds_seconds": thresholds, "scene_seeds": args.scenes,
        "training_seeds_per_learned_group": [42, 142, 242], "learned_policy_seeds": args.policy_seeds,
        "random_policy_seeds": args.policy_seeds, "planned_episodes": total,
        "new_training_steps": 0, "device": "cpu", "threads": 1,
        "comparison": "All groups use the same scene seeds and threshold grid. The same sampling stream is reused across thresholds.",
        "inference": "Learned-group dispersion is across three independently trained models after averaging scenes and policy streams. Random dispersion is across policy streams. Greedy dispersion is across scenes.",
        "metric_notes": {"acs": "mean over PoIs of their successful-service time fractions",
                         "fairness": "Jain fairness over PoI successful-service time fractions",
                         "failed_geometric_link_fraction": "geometrically covered UAV-PoI link slots without final successful communication, divided by all geometric link slots"},
    }
    save_json(output / "protocol.json", protocol)
    if args.pilot_only:
        save_json(output / "status.json", {"phase": "pilot_complete", "thresholds_ms": [value * 1000 for value in thresholds]})
        print(json.dumps(calibration, ensure_ascii=False, indent=2), flush=True)
        return
    started = time.monotonic()
    rows = []
    status_path = output / "status.json"
    jobs = [(group + "_sampled", seed, policy_seed) for group, seed in CHECKPOINTS for policy_seed in args.policy_seeds]
    jobs += [("uniform_random", seed, seed) for seed in args.policy_seeds]
    jobs += [("greedy", 0, 0)]
    try:
        with (output / "scores.csv").open("x", encoding="utf-8", newline="") as handle:
            writer = None
            for kind, replicate, policy_seed in jobs:
                agent = None
                if kind in ("attention_sampled", "mean_sampled"):
                    saved = saved_models[(kind.removesuffix("_sampled"), replicate)]
                    model = saved["config"]["model"]
                    agent = PPOAgent(**saved["config"]["agent"], emb_dim=model["emb_dim"], extractor_type=model.get("extractor", "mean"),
                                     use_neighbors=model.get("use_neighbors", True), device="cpu")
                    agent.load_state_dict(saved["state_dict"])
                    agent.eval()
                for index, threshold in enumerate(thresholds):
                    for scene in args.scenes:
                        path = traces / f"{kind}-rep{replicate}-policy{policy_seed}-tau{index}-scene{scene}.npz"
                        row = rollout(np, torch, make_env, greedy_actions, agent, config, kind, replicate, policy_seed, scene, threshold, path, args.save_traces)
                        if writer is None:
                            writer = csv.DictWriter(handle, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                        handle.flush()
                        rows.append(row)
                        save_json(status_path, {"phase": "running", "completed_episodes": len(rows), "planned_episodes": total,
                                               "last_group": kind, "last_threshold_ms": threshold * 1000,
                                               "elapsed_seconds": time.monotonic() - started})
                    print(f"{len(rows)}/{total} {kind} replicate={replicate} threshold={threshold * 1000:.6g}ms", flush=True)
        write_csv(output / "summary.csv", aggregate(np, rows))
        save_json(status_path, {"phase": "complete", "completed_episodes": len(rows), "planned_episodes": total,
                               "elapsed_seconds": time.monotonic() - started, "new_training_steps": 0})
    except Exception as error:
        save_json(status_path, {"phase": "failed", "completed_episodes": len(rows), "planned_episodes": total,
                               "error": str(error), "elapsed_seconds": time.monotonic() - started})
        raise


if __name__ == "__main__":
    main()
