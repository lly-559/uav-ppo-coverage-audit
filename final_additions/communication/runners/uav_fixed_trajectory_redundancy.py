"""Measure link redundancy on 24 frozen 100 ms trajectories and match closed-loop scores."""
from __future__ import annotations

import argparse
import copy
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sys
import time

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
LLY = Path("/home/uav4090/Lly")
CODE = LLY / "task2-eval-20261103-LaEPkI/action-opt-20261103/actor-init-20261103-v2/code"
CLOSED = LLY / "comm-delay-experiment/supplement-20261118-075734/results/scores.csv"
CHECKPOINTS = {
    ("attention", 42): LLY / "formal-attention-seed42-1c23235-voqbDI/train/model.pt",
    ("attention", 142): LLY / "formal-attention-seed142-1c23235-YQFOBG/train/model.pt",
    ("attention", 242): LLY / "formal-attention-seed242-1c23235-DkfHoL/train/model.pt",
    ("mean", 42): LLY / "formal-mean-seed42-1c23235-JgtTaE/train/model.pt",
    ("mean", 142): LLY / "formal-mean-seed142-1c23235-NI4hqT/train/model.pt",
    ("mean", 242): LLY / "formal-mean-seed242-1c23235-O87F43/train/model.pt",
}
METRICS = (
    "baseline_acs", "fixed_acs", "closed_acs", "direct_acs_delta", "feedback_acs_delta", "closed_acs_delta",
    "baseline_fairness", "fixed_fairness", "closed_fairness", "direct_fairness_delta", "feedback_fairness_delta",
    "rejected_link_count", "pure_link_lost_fraction", "rescued_rejected_link_count", "rescued_rejected_link_fraction",
    "affected_poi_slot_count", "rescued_affected_poi_slot_count", "lost_poi_slot_count", "unique_poi_slot_lost_fraction",
    "rescued_affected_poi_slot_fraction", "baseline_links_per_served_poi_slot",
)


def confined(path):
    resolved = Path(path).resolve()
    if LLY.is_symlink() or LLY.resolve() != LLY or not resolved.is_relative_to(LLY):
        raise ValueError("Every experiment path must resolve inside /home/uav4090/Lly")
    return resolved


def save_json(path, data):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def episode_key(group, replicate, policy_seed, scene_seed, threshold_ms):
    return (group, int(replicate), int(policy_seed), int(scene_seed), round(float(threshold_ms), 9))


def closed_scores(path):
    scores = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            key = episode_key(row["group"], row["replicate"], row["policy_seed"], row["scene_seed"], row["threshold_ms"])
            if key in scores:
                raise ValueError(f"Duplicate closed-loop episode {key}")
            scores[key] = row
    return scores


def coverage_metrics(np, success):
    rates = success.any(axis=1).mean(axis=0)
    acs = float(rates.mean())
    denominator = rates.size * float(np.square(rates).sum())
    fairness = float(rates.sum() ** 2 / denominator) if denominator else 0.0
    return acs, fairness


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def baseline_rollout(np, torch, make_env, greedy_actions, agent, config, group, policy_seed, scene):
    env = make_env(copy.deepcopy(config["env"]))
    obs, _ = env.reset(seed=scene)
    sampling_seed = int(np.random.SeedSequence([policy_seed, scene]).generate_state(1, dtype=np.uint64)[0])
    torch.random.default_generator.manual_seed(sampling_seed)
    random = np.random.default_rng(sampling_seed)
    arrays = {"positions_m": [env.uav_pos.copy()], "energy_j": [env.energy.copy()], "coverage_count": [env.cover_count.copy()]}
    for name in ("actions_m_s_rad", "physical_coverage", "communication_success", "link_delay_seconds", "link_rate_bps"):
        arrays[name] = []
    done = False
    with torch.no_grad():
        while not done:
            if group in ("attention_sampled", "mean_sampled"):
                normalized, _, _ = agent.act(obs, deterministic=False)
                action = agent.physical_actions(normalized, env.max_speed)
            elif group == "uniform_random":
                normalized = random.uniform(-1, 1, size=(env.uav_num, 2)).astype(np.float32)
                action = np.column_stack(((normalized[:, 0] + 1) * 0.5 * env.max_speed, normalized[:, 1] * np.pi)).astype(np.float32)
            else:
                action = greedy_actions(obs, map_size=env.map_size, max_speed=env.max_speed, flight_seconds=env.flight_seconds)
            obs, _, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            arrays["actions_m_s_rad"].append(action.copy())
            for name in ("physical_coverage", "communication_success", "link_delay_seconds", "link_rate_bps"):
                arrays[name].append(info[name].copy())
            arrays["positions_m"].append(env.uav_pos.copy())
            arrays["energy_j"].append(env.energy.copy())
            arrays["coverage_count"].append(env.cover_count.copy())
    arrays = {name: np.stack(values) for name, values in arrays.items()}
    arrays.update(poi_positions_m=env.poi_pos.copy(), scene_seed=np.asarray(scene), policy_seed=np.asarray(policy_seed),
                  sampling_seed=np.asarray(sampling_seed, dtype=np.uint64))
    return arrays, env.get_final_metrics(), env.t


def rejudge(np, success100, delay, threshold_seconds):
    success = success100 & (delay < threshold_seconds)
    served100 = success100.any(axis=1)
    served = success.any(axis=1)
    rejected = success100 & ~success
    affected = rejected.any(axis=1)
    rescued_slots = affected & served
    lost_slots = served100 & ~served
    rescued_links = rejected & served[:, None, :]
    rejected_count = int(rejected.sum())
    baseline_link_count = int(success100.sum())
    baseline_slot_count = int(served100.sum())
    affected_count = int(affected.sum())
    rescued_slot_count = int(rescued_slots.sum())
    lost_slot_count = int(lost_slots.sum())
    rescued_link_count = int(rescued_links.sum())
    if affected_count != rescued_slot_count + lost_slot_count:
        raise RuntimeError("Affected PoI slots must partition into rescued and lost slots")
    if rescued_link_count > rejected_count:
        raise RuntimeError("Rescued links cannot exceed rejected links")
    acs, fairness = coverage_metrics(np, success)
    return {
        "fixed_acs": acs, "fixed_fairness": fairness,
        "baseline_success_link_count": baseline_link_count,
        "fixed_success_link_count": int(success.sum()),
        "baseline_served_poi_slot_count": baseline_slot_count,
        "fixed_served_poi_slot_count": int(served.sum()),
        "rejected_link_count": rejected_count,
        "pure_link_lost_fraction": ratio(rejected_count, baseline_link_count),
        "rescued_rejected_link_count": rescued_link_count,
        "rescued_rejected_link_fraction": ratio(rescued_link_count, rejected_count),
        "affected_poi_slot_count": affected_count,
        "rescued_affected_poi_slot_count": rescued_slot_count,
        "lost_poi_slot_count": lost_slot_count,
        "unique_poi_slot_lost_fraction": ratio(lost_slot_count, baseline_slot_count),
        "rescued_affected_poi_slot_fraction": ratio(rescued_slot_count, affected_count),
        "baseline_links_per_served_poi_slot": ratio(baseline_link_count, baseline_slot_count),
    }


def aggregate(np, rows):
    replicates = []
    summaries = []
    for group in sorted({row["group"] for row in rows}):
        for threshold in sorted({row["threshold_ms"] for row in rows}):
            selected = [row for row in rows if row["group"] == group and row["threshold_ms"] == threshold]
            learned = group in ("attention_sampled", "mean_sampled")
            unit_field = "replicate" if learned else "scene_seed"
            units = sorted({row[unit_field] for row in selected})
            unit_rows = []
            for unit in units:
                members = [row for row in selected if row[unit_field] == unit]
                record = {"group": group, "threshold_ms": threshold, "unit_axis": unit_field, "unit": unit, "episodes": len(members)}
                for metric in METRICS:
                    values = [row[metric] for row in members if row[metric] is not None]
                    record[metric] = float(np.mean(values)) if values else None
                unit_rows.append(record)
                replicates.append(record)
            summary = {"group": group, "threshold_ms": threshold, "episode_count": len(selected), "units": len(units),
                       "dispersion_scope": "three model seeds after averaging three reused scenes" if learned else "three reused scenes at one fixed policy or rule"}
            for metric in METRICS:
                values = [row[metric] for row in unit_rows if row[metric] is not None]
                summary[metric + "_mean"] = float(np.mean(values)) if values else None
                summary[metric + "_std"] = float(np.std(values, ddof=1)) if len(values) > 1 else None
                summary[metric + "_valid_units"] = len(values)
            summaries.append(summary)
    return replicates, summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, help="New directory inside /home/uav4090/Lly")
    parser.add_argument("--code-root", default=str(CODE))
    parser.add_argument("--closed-scores", default=str(CLOSED))
    args = parser.parse_args()
    output = confined(args.output)
    code = confined(args.code_root)
    closed_path = confined(args.closed_scores)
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
    closed = closed_scores(closed_path)
    scenes = [11000, 11001, 11002]
    thresholds_ms = [1.0, 4.0, 15.0, 30.0, 100.0]
    jobs = [(group + "_sampled", seed, 20012) for group, seed in CHECKPOINTS]
    jobs += [("uniform_random", 20012, 20012), ("greedy", 0, 0)]
    saved_models = {key: torch.load(confined(path), map_location="cpu", weights_only=True) for key, path in CHECKPOINTS.items()}
    base_config = copy.deepcopy(saved_models[("attention", 42)]["config"])
    baseline_seconds = float(base_config["env"]["physics_config"]["channel"]["delay_threshold_seconds"])
    if baseline_seconds != 0.1:
        raise ValueError("The frozen baseline model must use the 100 ms channel threshold")
    for key, saved in saved_models.items():
        if saved["config"]["env"] != base_config["env"]:
            raise ValueError(f"Physical training configuration differs for {key}")
    for group, replicate, policy in jobs:
        for scene in scenes:
            for threshold in thresholds_ms:
                key = episode_key(group, replicate, policy, scene, threshold)
                if key not in closed:
                    raise KeyError(f"Missing matched closed-loop episode {key}")
    protocol = {
        "experiment": "fixed_100ms_trajectory_link_redundancy_mechanism_subset",
        "created_utc": datetime.now(timezone.utc).isoformat(), "code_root": str(code), "closed_scores": str(closed_path),
        "checkpoints": {f"{key[0]}-seed{key[1]}": str(path) for key, path in CHECKPOINTS.items()},
        "baseline_config": base_config, "scenes": scenes, "learned_and_random_policy_seed": 20012,
        "greedy_policy_seed_label": 0, "thresholds_ms": thresholds_ms, "baseline_rollouts": 24, "new_training_steps": 0,
        "rejudgement": "S_tau = S_100 & (delay_seconds < tau_seconds)",
        "rescued_rejected_links": "sum((S_100 & ~S_tau) & any_UAV(S_tau))",
        "poi_slot_partition": "affected_poi_slots = rescued_affected_poi_slots + lost_poi_slots",
        "decomposition": "direct = fixed_tau - baseline_100; feedback = closed_tau - fixed_tau",
        "baseline_match_absolute_tolerance": 1e-6,
        "scope": "Mechanism subset of three previously evaluated scenes and one sampling stream. This is not an additional generalization test.",
        "dispersion": "Learned groups average the three scenes within each model, then report dispersion across three trained models. Random and greedy dispersion describes three scenes.",
    }
    save_json(output / "protocol.json", protocol)
    traces = output / "trajectories"
    traces.mkdir()
    started = time.monotonic()
    completed = 0
    rows = []
    status_path = output / "status.json"
    try:
        with (output / "fixed_vs_closed.csv").open("x", encoding="utf-8", newline="") as handle:
            writer = None
            for group, replicate, policy_seed in jobs:
                agent = None
                if group in ("attention_sampled", "mean_sampled"):
                    saved = saved_models[(group.removesuffix("_sampled"), replicate)]
                    model = saved["config"]["model"]
                    agent = PPOAgent(**saved["config"]["agent"], emb_dim=model["emb_dim"], extractor_type=model.get("extractor", "mean"),
                                     use_neighbors=model.get("use_neighbors", True), device="cpu")
                    agent.load_state_dict(saved["state_dict"])
                    agent.eval()
                for scene in scenes:
                    arrays, environment_metrics, steps = baseline_rollout(np, torch, make_env, greedy_actions, agent, base_config, group, policy_seed, scene)
                    success100 = arrays["communication_success"].astype(bool)
                    delay = arrays["link_delay_seconds"]
                    baseline_acs, baseline_fairness = coverage_metrics(np, success100)
                    reference = closed[episode_key(group, replicate, policy_seed, scene, 100)]
                    differences = [abs(baseline_acs - float(reference["acs"])), abs(baseline_fairness - float(reference["fairness"]))]
                    if any(not math.isfinite(value) or value > 1e-6 for value in differences):
                        raise RuntimeError(f"100 ms episode differs from closed-loop baseline for {(group, replicate, policy_seed, scene)}: ACS/Jain errors {differences}")
                    if any(abs(actual - expected) > 1e-6 for actual, expected in zip((baseline_acs, baseline_fairness), environment_metrics)):
                        raise RuntimeError("Recomputed coverage metrics differ from the environment metrics")
                    trace_name = f"{group}-rep{replicate}-policy{policy_seed}-scene{scene}.npz"
                    np.savez_compressed(traces / trace_name, **arrays)
                    for threshold_ms in thresholds_ms:
                        reference = closed[episode_key(group, replicate, policy_seed, scene, threshold_ms)]
                        if int(reference["steps"]) != steps:
                            raise RuntimeError("Matched fixed and closed episodes have different time horizons")
                        metrics = rejudge(np, success100, delay, threshold_ms / 1000)
                        closed_acs, closed_fairness = float(reference["acs"]), float(reference["fairness"])
                        row = {"group": group, "replicate": replicate, "policy_seed": policy_seed, "scene_seed": scene,
                               "threshold_ms": threshold_ms, "steps": steps, "baseline_acs": baseline_acs,
                               "baseline_fairness": baseline_fairness, **metrics, "closed_acs": closed_acs, "closed_fairness": closed_fairness,
                               "direct_acs_delta": metrics["fixed_acs"] - baseline_acs,
                               "feedback_acs_delta": closed_acs - metrics["fixed_acs"], "closed_acs_delta": closed_acs - baseline_acs,
                               "direct_fairness_delta": metrics["fixed_fairness"] - baseline_fairness,
                               "feedback_fairness_delta": closed_fairness - metrics["fixed_fairness"],
                               "baseline_match_acs_error": differences[0], "baseline_match_fairness_error": differences[1],
                               "trajectory_file": "trajectories/" + trace_name}
                        if writer is None:
                            writer = csv.DictWriter(handle, fieldnames=list(row))
                            writer.writeheader()
                        writer.writerow(row)
                        rows.append(row)
                    handle.flush()
                    completed += 1
                    save_json(status_path, {"phase": "running", "completed_baseline_rollouts": completed, "planned_baseline_rollouts": 24,
                                           "linked_threshold_rows": len(rows), "elapsed_seconds": time.monotonic() - started})
                    print(f"{completed}/24 {group} replicate={replicate} scene={scene}", flush=True)
        replicates, summaries = aggregate(np, rows)
        write_csv(output / "replicate_scores.csv", replicates)
        write_csv(output / "summary.csv", summaries)
        save_json(status_path, {"phase": "complete", "completed_baseline_rollouts": completed, "linked_threshold_rows": len(rows),
                               "elapsed_seconds": time.monotonic() - started, "new_training_steps": 0})
    except Exception as error:
        save_json(status_path, {"phase": "failed", "completed_baseline_rollouts": completed, "linked_threshold_rows": len(rows),
                               "error": str(error), "elapsed_seconds": time.monotonic() - started})
        raise


if __name__ == "__main__":
    main()
