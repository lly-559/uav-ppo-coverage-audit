"""Summarize frozen-checkpoint diagnostics with separate training and policy seeds."""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
from pathlib import Path
import shutil

import numpy as np

from scripts.summarize_experiments import _scene_scores, trajectory_diagnostics

METRICS = ("acs", "fairness")
TABLES = ("group_scores", "checkpoint_scores", "policy_repeat_scores", "paired_checkpoint_deltas",
          "paired_scene_deltas", "evaluation_scenes", "trajectory_diagnostics")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _distinct(values, minimum, label):
    if len(values) < minimum or len(set(values)) != len(values):
        raise ValueError(f"{label} must contain at least {minimum} distinct seeds.")


def _aligned(episodes, scene_seeds):
    _scene_scores(episodes, scene_seeds)
    by_seed = {row["seed"]: row for row in episodes}
    return np.array([[by_seed[seed][metric] for metric in METRICS] for seed in scene_seeds], dtype=np.float64)


def aggregate_action_modes(models, training_seeds, policy_seeds, scene_seeds):
    """Average policy repeats and scenes within models; SD uses model means only."""
    _distinct(training_seeds, 3, "Training seeds")
    _distinct(policy_seeds, 2, "Policy seeds")
    _distinct(scene_seeds, 1, "Scene seeds")
    actual = [row["training_seed"] for row in models]
    if len(set(actual)) != len(actual) or set(actual) != set(training_seeds):
        raise ValueError("Missing, duplicate or unexpected training seed.")
    checkpoints, repeats, scene_deltas, checkpoint_deltas = [], [], [], []
    means = {"deterministic": [], "sampled": []}
    deltas = []
    for model in sorted(models, key=lambda row: row["training_seed"]):
        seed = model["training_seed"]
        actual_policy = [row["policy_seed"] for row in model["sampled"]]
        if len(set(actual_policy)) != len(actual_policy) or set(actual_policy) != set(policy_seeds):
            raise ValueError("Missing, duplicate or unexpected policy repeat.")
        det = _aligned(model["deterministic"]["episodes"], scene_seeds)
        sampled = np.stack([_aligned(row["episodes"], scene_seeds)
                            for row in sorted(model["sampled"], key=lambda row: row["policy_seed"])])
        for policy, scores in zip(sorted(policy_seeds), sampled):
            row = {"training_seed": seed, "policy_seed": policy, "evaluation_scene_count": len(scene_seeds)}
            for i, metric in enumerate(METRICS):
                row[metric + "_mean"] = float(scores[:, i].mean())
            repeats.append(row)
        sampled_scene_means = sampled.mean(axis=0)
        for mode, scores in (("deterministic", det), ("sampled", sampled_scene_means)):
            mean = scores.mean(axis=0)
            means[mode].append(mean)
            row = {"training_seed": seed, "action_mode": mode, "evaluation_scene_count": len(scene_seeds),
                   "policy_repeat_count": len(policy_seeds) if mode == "sampled" else 0}
            for i, metric in enumerate(METRICS):
                row[metric + "_mean"] = float(mean[i])
                row[metric + "_std_across_policy_repeat_means"] = (
                    float(sampled.mean(axis=1)[:, i].std(ddof=1)) if mode == "sampled" else None)
            checkpoints.append(row)
        delta = sampled_scene_means - det
        deltas.append(delta.mean(axis=0))
        for scene, det_score, sampled_score, gain in zip(scene_seeds, det, sampled_scene_means, delta):
            row = {"training_seed": seed, "scene_seed": scene}
            for i, metric in enumerate(METRICS):
                row[metric + "_deterministic"] = float(det_score[i])
                row[metric + "_sampled_policy_mean"] = float(sampled_score[i])
                row[metric + "_delta"] = float(gain[i])
            scene_deltas.append(row)
        checkpoint_deltas.append({"training_seed": seed,
            **{metric + "_delta_mean": float(delta[:, i].mean()) for i, metric in enumerate(METRICS)}})
    mode_scores = []
    for mode, values in means.items():
        values = np.array(values)
        row = {"action_mode": mode, "training_seed_count": len(training_seeds),
               "evaluation_scene_count_per_checkpoint": len(scene_seeds),
               "policy_repeat_count": len(policy_seeds) if mode == "sampled" else 0,
               "std_ddof": 1, "dispersion_scope": "training seeds after averaging scenes and policy repeats"}
        for i, metric in enumerate(METRICS):
            row[metric + "_mean"] = float(values[:, i].mean())
            row[metric + "_std_across_training_seeds"] = float(values[:, i].std(ddof=1))
        mode_scores.append(row)
    deltas = np.array(deltas)
    paired = {"training_seed_count": len(training_seeds), "std_ddof": 1}
    for i, metric in enumerate(METRICS):
        paired[metric + "_delta_mean"] = float(deltas[:, i].mean())
        paired[metric + "_delta_std_across_training_seeds"] = float(deltas[:, i].std(ddof=1))
    return {"mode_scores": mode_scores, "checkpoint_scores": checkpoints, "policy_repeat_scores": repeats,
            "paired_scene_deltas": scene_deltas, "paired_checkpoint_deltas": checkpoint_deltas,
            "paired_group_delta": paired}


def check_evaluation_pair(old, new, manifest, mode, policy_seed):
    """Permit the declared evaluation-only change while freezing weights and physics."""
    for key in ("checkpoint", "evaluation_config", "training_config_from_checkpoint"):
        left, right = old[key], new[key]
        if key == "checkpoint":
            left, right = left["sha256"], right["sha256"]
        if left != right:
            raise ValueError(f"Frozen {key} changed.")
    for payload, commit in ((old, manifest["training_commit"]), (new, manifest["evaluation_commit"])):
        provenance = payload["provenance"]
        if provenance["git"]["commit"] != commit or provenance["git"]["dirty"] is not False:
            raise ValueError("Unexpected or dirty evaluation commit.")
        if (payload["evaluation"]["seeds"] != manifest["scene_seeds"] or payload["evaluation"]["device"] != "cpu"
                or payload["evaluation"]["max_steps"] != manifest["max_steps"]):
            raise ValueError("Scene seeds, device or horizon changed.")
    if old["evaluation"]["action_mode"] != "deterministic" or new["evaluation"]["action_mode"] != mode:
        raise ValueError("Unexpected action mode.")
    if mode == "sampled" and new["evaluation"].get("policy_seed") != policy_seed:
        raise ValueError("Unexpected policy seed.")
    if mode == "deterministic" and new["evaluation"] != old["evaluation"]:
        raise ValueError("Deterministic evaluation metadata changed.")
    if new["provenance"]["source_sha256"] != manifest["source_sha256"]:
        raise ValueError("Diagnostic source hashes differ from the manifest.")
    for name, digest in old["provenance"]["source_sha256"].items():
        if name != "scripts/evaluate.py" and new["provenance"]["source_sha256"].get(name) != digest:
            raise ValueError(f"Frozen source changed: {name}")
    if old["provenance"]["versions"] != new["provenance"]["versions"]:
        raise ValueError("Runtime versions or thread counts changed.")


def _check_trace(old_path, path, old_row, row, mode, policy, map_size):
    if sha256(old_path) != old_row["trajectory_sha256"] or sha256(path) != row["trajectory_sha256"]:
        raise ValueError("Trajectory checksum mismatch.")
    compared = 0
    with np.load(old_path, allow_pickle=False) as baseline, np.load(path, allow_pickle=False) as trace:
        if set(baseline.files) != set(trace.files):
            raise ValueError("Trajectory fields changed.")
        if mode == "deterministic" and row != old_row:
            raise ValueError("Deterministic episode changed.")
        for name in trace.files:
            value = trace[name]
            valid = np.isfinite(value)
            if name == "link_delay_seconds":
                valid |= np.isposinf(value)
            if not valid.all():
                raise ValueError(f"Invalid NaN/Inf in {name}")
            if mode == "deterministic":
                if value.dtype != baseline[name].dtype or not np.array_equal(value, baseline[name]):
                    raise ValueError("Deterministic trajectory changed.")
                compared += 1
        for name in ("positions_m", "energy_j", "coverage_count"):
            if not np.array_equal(trace[name][0], baseline[name][0]):
                raise ValueError("Initial scene changed.")
        if not np.array_equal(trace["poi_positions_m"], baseline["poi_positions_m"]):
            raise ValueError("PoI positions changed.")
        if mode == "sampled":
            derived = int(np.random.SeedSequence([policy, row["seed"]]).generate_state(1, dtype=np.uint64)[0])
            if row.get("sampling_seed") != derived:
                raise ValueError("Incorrect derived sampling seed.")
        description = trajectory_diagnostics(trace, map_size=map_size)
        rates = trace["coverage_count"][-1].astype(np.float64) / row["steps"]
        fairness = rates.sum() ** 2 / (len(rates) * np.square(rates).sum()) if np.any(rates) else 0.
        if (description["steps"] != row["steps"] or not np.isclose(row["acs"], rates.mean(), rtol=0, atol=1e-7)
                or not np.isclose(row["fairness"], fairness, rtol=0, atol=1e-6)):
            raise ValueError("Metrics disagree with trajectory coverage counts.")
    return description, compared


def analyze_manifest(path):
    """Read portable, relative run paths; audit traces before calculating statistics."""
    path = Path(path).resolve()
    manifest = json.loads(path.read_text(encoding="utf-8"))
    base = path.parent
    tables = {name: [] for name in TABLES}
    cases, case_sources, sources, paired_groups = [], [], [], []
    arrays_compared, common_config = 0, None
    group_names = [group["name"] for group in manifest["groups"]]
    if not group_names or len(set(group_names)) != len(group_names):
        raise ValueError("Groups must be nonempty and distinct.")

    def load(relative):
        file = base / relative
        sources.append({"file": Path(relative).as_posix(), "sha256": sha256(file)})
        return json.loads(file.read_text(encoding="utf-8"))

    for group in manifest["groups"]:
        models, trace_lookup = [], {}
        for run in group["runs"]:
            seed = run["training_seed"]
            diagnostic, formal = Path(run["folder"]), Path(run["formal_folder"])
            train = load(formal / "train/training.json")
            old = load(formal / "evaluation/evaluation.json")
            config = train["effective_config"]
            if (train["status"] != "completed" or train["training"]["master_seed"] != seed
                    or train["training"]["initialization"] != "random" or train["training"]["action_mode"] != "sampled"
                    or train["training"]["episodes"] != config["train"]["episodes"]
                    or train["checkpoint"]["sha256"] != old["checkpoint"]["sha256"]
                    or config != old["training_config_from_checkpoint"] or config != old["evaluation_config"]
                    or train["provenance"]["git"]["commit"] != manifest["training_commit"]
                    or train["provenance"]["git"]["dirty"] is not False):
                raise ValueError("Training identity, budget or initialization changed.")
            if "environment_seeds" in train["training"] and set(train["training"]["environment_seeds"]) & set(manifest["scene_seeds"]):
                raise ValueError("Training and evaluation scene seeds overlap.")
            normalized = copy.deepcopy(config)
            normalized.pop("seed")
            normalized["model"].pop("extractor", None)
            normalized["model"].pop("use_neighbors", None)
            normalized["train"].pop("checkpoint", None)
            if common_config is None:
                common_config = normalized
            if normalized != common_config:
                raise ValueError("Environment, PPO settings or training budget differ across models.")
            model = {"training_seed": seed, "sampled": []}
            _scene_scores(old["episodes"], manifest["scene_seeds"])
            old_rows = {row["seed"]: row for row in old["episodes"]}
            for policy in (None, *sorted(manifest["policy_seeds"])):
                mode = "deterministic" if policy is None else "sampled"
                job = diagnostic / ("deterministic" if policy is None else f"sampled-policy{policy}") / "evaluation"
                evaluation = load(job / "evaluation.json")
                check_evaluation_pair(old, evaluation, manifest, mode, policy)
                _scene_scores(evaluation["episodes"], manifest["scene_seeds"])
                scores = _aligned(evaluation["episodes"], manifest["scene_seeds"])
                if "summary" in evaluation:
                    for i, metric in enumerate(METRICS):
                        if (not np.isclose(evaluation["summary"][metric + "_mean"], scores[:, i].mean(), rtol=0, atol=1e-12)
                                or not np.isclose(evaluation["summary"][metric + "_std"], scores[:, i].std(ddof=1), rtol=0, atol=1e-12)):
                            raise ValueError("Recorded summary disagrees with scene scores.")
                if policy is None:
                    model["deterministic"] = evaluation
                else:
                    model["sampled"].append({"policy_seed": policy, "episodes": evaluation["episodes"]})
                for row in sorted(evaluation["episodes"], key=lambda row: row["seed"]):
                    scene = row["seed"]
                    relative = job / row["trajectory_file"]
                    old_path = base / formal / "evaluation" / old_rows[scene]["trajectory_file"]
                    desc, compared = _check_trace(old_path, base / relative, old_rows[scene], row, mode, policy, config["env"]["map_size"])
                    arrays_compared += compared
                    identity = {"group": group["name"], "training_seed": seed, "action_mode": mode, "policy_seed": policy}
                    tables["evaluation_scenes"].append({**identity, **row})
                    tables["trajectory_diagnostics"].append({**identity, "scene_seed": scene, **desc})
                    sources.append({"file": relative.as_posix(), "sha256": row["trajectory_sha256"]})
                    trace_lookup[seed, policy, scene] = (row, desc, base / relative)
            models.append(model)
        result = aggregate_action_modes(models, manifest["training_seeds"], manifest["policy_seeds"], manifest["scene_seeds"])
        for name in ("checkpoint_scores", "policy_repeat_scores", "paired_checkpoint_deltas", "paired_scene_deltas"):
            tables[name].extend({"group": group["name"], **row} for row in result[name])
        tables["group_scores"].extend({"group": group["name"], **row} for row in result["mode_scores"])
        paired_groups.append({"group": group["name"], **result["paired_group_delta"]})
        checkpoints = sorted((row for row in result["checkpoint_scores"] if row["action_mode"] == "sampled"),
                             key=lambda row: (row["acs_mean"], row["training_seed"]))
        chosen = checkpoints[len(checkpoints) // 2]["training_seed"]
        repeats = sorted((row for row in result["policy_repeat_scores"] if row["training_seed"] == chosen),
                         key=lambda row: (row["acs_mean"], row["policy_seed"]))
        chosen_policy = repeats[len(repeats) // 2]["policy_seed"]
        for policy in (None, chosen_policy):
            row, desc, source = trace_lookup[chosen, policy, manifest["scene_seeds"][0]]
            mode = "deterministic" if policy is None else "sampled"
            cases.append({"group": group["name"], "training_seed": chosen, "action_mode": mode, "policy_seed": policy,
                "scene_seed": row["seed"], "acs": row["acs"], "fairness": row["fairness"], **desc,
                "trajectory_file": f"cases/{group['name']}_{mode}_seed_{row['seed']}.npz",
                "trajectory_sha256": row["trajectory_sha256"]})
            case_sources.append(source)
    summary = {"schema_version": 1, "training_commit": manifest["training_commit"],
               "evaluation_commit": manifest["evaluation_commit"], "training_steps_added": 0,
               "training_seeds": manifest["training_seeds"], "policy_seeds": manifest["policy_seeds"],
               "scene_seeds": manifest["scene_seeds"], "matched_configuration": common_config,
               "raw_archive_sha256": manifest["raw_archive_sha256"], "manifest_sha256": sha256(path),
               "analysis_source_sha256": sha256(__file__),
               "trajectory_analysis_source_sha256": sha256(Path(__file__).with_name("summarize_experiments.py")),
               "groups": tables["group_scores"], "paired_group_deltas": paired_groups,
               "deterministic_arrays_compared": arrays_compared, "scene_episodes": len(tables["evaluation_scenes"]),
               "representative_selection": "Median checkpoint by sampled ACS averaged over all scenes and policy repeats; median policy repeat by mean ACS; first declared scene; descriptive only.",
               "cases": cases, "sources": sources,
               "limits": ["Primary deterministic evaluation is preserved; this is a separate frozen-checkpoint diagnostic.",
                          "Policy repeats are not independent training seeds. Group SD uses model means, n=3 in this experiment.",
                          "Trajectory descriptions do not establish overfitting or a PPO defect."]}
    return {"summary": summary, **tables, "case_sources": case_sources}


def write_outputs(bundle, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for name in TABLES:
        rows = bundle[name]
        with (output / (name + ".csv")).open("x", newline="", encoding="utf-8") as handle:
            if rows:
                fields = list(dict.fromkeys(key for row in rows for key in row))
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
    for case, source in zip(bundle["summary"]["cases"], bundle.get("case_sources", [])):
        target = output / case["trajectory_file"]
        target.parent.mkdir(exist_ok=True)
        with Path(source).open("rb") as src, target.open("xb") as dst:
            shutil.copyfileobj(src, dst)
    with (output / "summary.json").open("x", encoding="utf-8") as handle:
        json.dump(bundle["summary"], handle, indent=2, allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="JSON with relative diagnostic and formal run folders.")
    parser.add_argument("--output-dir", required=True, help="Fresh directory for CSV/JSON and descriptive cases.")
    args = parser.parse_args()
    if Path(args.output_dir).exists():
        raise FileExistsError(f"Preserve existing results: {args.output_dir}")
    bundle = analyze_manifest(args.manifest)
    write_outputs(bundle, args.output_dir)
    print(json.dumps({"groups": bundle["summary"]["groups"], "scene_episodes": bundle["summary"]["scene_episodes"],
                      "deterministic_arrays_compared": bundle["summary"]["deterministic_arrays_compared"]}))


if __name__ == "__main__":
    main()
