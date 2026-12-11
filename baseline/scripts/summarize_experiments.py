"""Summarize matched PPO experiments; scene variation is not seed variation."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np


def check_comparability(records, rule, *, expected_commit):
    if not records:
        raise ValueError("No learned-policy records supplied.")
    reference = copy.deepcopy(records[0][0]["effective_config"])
    reference.pop("seed")
    reference["model"].pop("extractor")
    reference["model"].pop("use_neighbors")
    reference["train"].pop("checkpoint")
    reference_hashes = records[0][0]["provenance"]["source_sha256"]
    for payload in [p for pair in records for p in pair] + [rule]:
        provenance = payload["provenance"]
        if provenance["git"] != {"commit": expected_commit, "dirty": False, "status": ""}:
            raise ValueError("All records must use the same clean frozen commit.")
        if not reference_hashes or provenance["source_sha256"] != reference_hashes:
            raise ValueError("Experiment source hashes differ.")
    for train, evaluation in records:
        config = train["effective_config"]
        if train["status"] != "completed" or config != evaluation["evaluation_config"] or config != evaluation["training_config_from_checkpoint"]:
            raise ValueError("Training and evaluation configuration disagree.")
        normalized = copy.deepcopy(config)
        normalized.pop("seed")
        normalized["model"].pop("extractor")
        normalized["model"].pop("use_neighbors")
        normalized["train"].pop("checkpoint")
        if normalized != reference:
            raise ValueError("Environment, PPO settings, embedding size or training budget differ.")
        training = train["training"]
        if (training["episodes"] != config["train"]["episodes"] or training["master_seed"] != config["seed"]
                or training["environment_seeds"] != list(range(config["seed"], config["seed"] + training["episodes"]))
                or training["initialization"] != "random" or training["action_mode"] != "sampled" or training["device"] != "cpu"):
            raise ValueError("Training seed, initialization, sampling mode or device differs from protocol.")
        for payload in (train, evaluation):
            if payload["provenance"]["versions"]["torch_num_threads"] != 1:
                raise ValueError("The frozen CPU protocol requires one Torch thread.")
        if evaluation["evaluation"] != {"seeds": rule["evaluation"]["seeds"], "device": "cpu", "action_mode": "deterministic", "max_steps": config["env"]["max_steps"]}:
            raise ValueError("Evaluation scenes, action mode, device or horizon differ.")
    if rule["evaluation_config"]["env"] != reference["env"] or rule["evaluation"]["action_mode"] != "deterministic_rule" or rule["evaluation"]["device"] != "cpu" or rule["evaluation"]["max_steps"] != reference["env"]["max_steps"]:
        raise ValueError("Rule evaluation uses a different environment or horizon.")
    return reference


def _scene_scores(rows, expected_seeds):
    if not expected_seeds or len(set(expected_seeds)) != len(expected_seeds):
        raise ValueError("Declared evaluation scene seeds must be nonempty and distinct.")
    seeds = [row["seed"] for row in rows]
    if len(seeds) != len(set(seeds)) or set(seeds) != set(expected_seeds):
        raise ValueError("Evaluation scene seeds must match the protocol without duplicates.")
    scores = np.array([[row["acs"], row["fairness"]] for row in rows], dtype=np.float64)
    if not np.isfinite(scores).all() or np.any(scores < 0) or np.any(scores > 1 + 1e-6):
        raise ValueError("Evaluation scores must be finite and between zero and one.")
    return scores


def aggregate_scores(evaluations, training_seeds, evaluation_seeds):
    """First average scenes per checkpoint, then measure variation across models."""
    actual = [row["training_seed"] for row in evaluations]
    if len(training_seeds) < 3 or len(set(training_seeds)) != len(training_seeds):
        raise ValueError("At least three distinct training seeds are required.")
    if len(actual) != len(set(actual)) or set(actual) != set(training_seeds):
        raise ValueError("Missing, duplicate, or unexpected training seed.")
    checkpoints = []
    for row in sorted(evaluations, key=lambda row: row["training_seed"]):
        scores = _scene_scores(row["episodes"], evaluation_seeds)
        result = {"training_seed": row["training_seed"], "evaluation_scene_count": len(scores)}
        for index, metric in enumerate(("acs", "fairness")):
            result[metric + "_mean"] = float(scores[:, index].mean())
            result[metric + "_std_across_evaluation_scenes"] = float(scores[:, index].std(ddof=1)) if len(scores) > 1 else None
        checkpoints.append(result)
    means = np.array([[row["acs_mean"], row["fairness_mean"]] for row in checkpoints])
    result = {"training_seed_count": len(means), "evaluation_scene_count_per_checkpoint": len(evaluation_seeds),
              "std_ddof": 1, "dispersion_scope": "independent training seeds after averaging fixed evaluation scenes",
              "checkpoints": checkpoints}
    for index, metric in enumerate(("acs", "fairness")):
        result[metric + "_mean"] = float(means[:, index].mean())
        result[metric + "_std_across_training_seeds"] = float(means[:, index].std(ddof=1))
    return result


def aggregate_rule(episodes, evaluation_seeds):
    scores = _scene_scores(episodes, evaluation_seeds)
    result = {"training_seed_count": None, "evaluation_scene_count": len(scores), "std_ddof": 1,
              "dispersion_scope": "evaluation scenes for a deterministic rule; no training stage"}
    for index, metric in enumerate(("acs", "fairness")):
        result[metric + "_mean"] = float(scores[:, index].mean())
        result[metric + "_std_across_training_seeds"] = None
        result[metric + "_std_across_evaluation_scenes"] = float(scores[:, index].std(ddof=1)) if len(scores) > 1 else None
    return result


def trajectory_diagnostics(z, *, map_size):
    """Descriptive trajectory facts; these alone do not establish causation."""
    positions, energy, counts = z["positions_m"], z["energy_j"], z["coverage_count"]
    physical, success = z["physical_coverage"], z["communication_success"]
    if positions.ndim != 3 or positions.shape[-1] != 2 or len(positions) < 2:
        raise ValueError("A trajectory needs reset state plus at least one action.")
    steps, uavs = len(positions) - 1, positions.shape[1]
    if energy.shape != (steps + 1, uavs) or counts.ndim != 2 or len(counts) != steps + 1:
        raise ValueError("State dimensions do not match the trajectory.")
    if physical.shape != success.shape or success.shape != (steps, uavs, counts.shape[1]):
        raise ValueError("Link dimensions do not match the trajectory.")
    if not all(np.isfinite(a).all() for a in (positions, energy, counts)) or np.any(energy < 0):
        raise ValueError("States must be finite and energy nonnegative.")
    if not np.array_equal(np.diff(counts, axis=0), success.any(axis=1)) or np.any(success & ~physical):
        raise ValueError("Successful communication and coverage increments disagree.")
    boundary = np.any((positions[1:] == 0) | (positions[1:] == map_size), axis=-1)
    stationary = np.linalg.norm(np.diff(positions, axis=0), axis=-1) < 1e-3
    physical_links = int(physical.sum())
    return {"steps": steps, "ever_successfully_served_pois": int(np.count_nonzero(counts[-1])),
            "boundary_fraction_of_uav_steps": float(boundary.mean()),
            "stationary_fraction_of_uav_steps": float(stationary.mean()),
            "failed_fraction_of_physical_links": 1 - float(success.sum()) / physical_links if physical_links else None,
            "final_position_unique_count": int(np.unique(positions[-1], axis=0).shape[0]),
            "min_remaining_energy_j": float(energy[-1].min()), "any_uav_depleted": bool(np.any(energy[-1] <= 0))}


def representative_training_seed(checkpoints):
    ordered = sorted(checkpoints, key=lambda row: (row["acs_mean"], row["training_seed"]))
    if not ordered:
        raise ValueError("At least one checkpoint is required.")
    return ordered[len(ordered) // 2]["training_seed"]


def write_outputs(bundle, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for name in ("group_scores", "checkpoint_scores", "evaluation_scenes", "training_curves", "trajectory_diagnostics"):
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
        with Path(source).open("rb") as src, target.open("xb") as dest:
            shutil.copyfileobj(src, dest)
    with (output / "summary.json").open("x", encoding="utf-8") as handle:
        json.dump(bundle["summary"], handle, indent=2, ensure_ascii=False, allow_nan=False)


def analyze_manifest(path):
    """Read all declared runs. Paths in the manifest are relative to its folder."""
    path = Path(path).resolve()
    manifest = json.loads(path.read_text(encoding="utf-8"))
    base = path.parent
    sources, records, loaded = [], [], []

    def load(relative):
        source = base / relative
        sources.append({"file": str(relative).replace("\\", "/"), "sha256": hashlib.sha256(source.read_bytes()).hexdigest()})
        return json.loads(source.read_text(encoding="utf-8"))

    for group in manifest["groups"]:
        for run in group["runs"]:
            directory = Path(run["directory"])
            train = load(directory / "train/training.json")
            evaluation = load(directory / "evaluation/evaluation.json")
            if train["training"]["master_seed"] != run["training_seed"]:
                raise ValueError("Run label and training master seed disagree.")
            if train["effective_config"]["model"] != {"emb_dim": manifest["emb_dim"], "extractor": group["extractor"], "use_neighbors": group["use_neighbors"]}:
                raise ValueError("Group label and trained model configuration disagree.")
            if train["checkpoint"]["sha256"] != evaluation["checkpoint"]["sha256"]:
                raise ValueError("Evaluation used a different checkpoint.")
            if len(train["episodes"]) != train["training"]["episodes"]:
                raise ValueError("Training curve is incomplete.")
            records.append((train, evaluation))
            loaded.append((group["name"], run["training_seed"], directory, train, evaluation))
    rule_directory = Path(manifest["rule"]["directory"])
    rule = load(rule_directory / "evaluation/evaluation.json")
    reference = check_comparability(records, rule, expected_commit=manifest["code_commit"])
    scene_seeds = manifest["evaluation_seeds"]
    if len(set(scene_seeds)) != len(scene_seeds) or not scene_seeds or rule["evaluation"]["seeds"] != scene_seeds:
        raise ValueError("Manifest scene seeds are empty, duplicated or differ from the recorded protocol.")
    if len({group["name"] for group in manifest["groups"]}) != len(manifest["groups"]):
        raise ValueError("Duplicate group name.")
    groups, checkpoint_rows, scenes, curves, diagnostics, cases, case_sources = [], [], [], [], [], [], []
    for group in manifest["groups"]:
        group_runs = [row for row in loaded if row[0] == group["name"]]
        result = aggregate_scores([{"training_seed": seed, "episodes": evaluation["episodes"]}
                                   for _, seed, _, _, evaluation in group_runs], manifest["training_seeds"], scene_seeds)
        for checkpoint in result["checkpoints"]:
            checkpoint_rows.append({"group": group["name"], **checkpoint})
        groups.append({"group": group["name"], **{key: value for key, value in result.items() if key != "checkpoints"}})
        chosen_seed = representative_training_seed(result["checkpoints"])
        for name, seed, directory, train, evaluation in group_runs:
            for row in train["episodes"]:
                curves.append({"group": name, "training_seed": seed, **row})
            _collect_scenes(base, directory, name, seed, evaluation, reference["env"], scenes, diagnostics, sources, cases, case_sources,
                            selected_scene=scene_seeds[0] if seed == chosen_seed else None)
            if set(scene_seeds) & set(train["training"]["environment_seeds"]):
                raise ValueError("Training and evaluation scene seeds overlap.")
    groups.append({"group": manifest["rule"]["name"], **aggregate_rule(rule["episodes"], scene_seeds)})
    _collect_scenes(base, rule_directory, manifest["rule"]["name"], None, rule, reference["env"], scenes, diagnostics, sources, cases, case_sources,
                    selected_scene=scene_seeds[0])
    summary = {"schema_version": 1, "experiment_commit": manifest["code_commit"],
               "analysis_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               "manifest_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
               "training_seeds": manifest["training_seeds"], "evaluation_seeds": scene_seeds,
               "matched_configuration": reference, "groups": groups, "sources": sources,
               "representative_selection": "Descriptive selection: median checkpoint by mean evaluation ACS; ties by training seed. First declared evaluation scene for every group.",
               "cases": cases,
               "limits": ["PPO training-seed SD and rule scene SD describe different sources of variation.",
                          "Trajectory measurements are descriptive; they do not identify a causal PPO or attention defect.",
                          "Training curves use sampled actions and changing scenes; final evaluation uses deterministic actions and independent fixed scenes."]}
    return {"summary": summary, "group_scores": groups, "checkpoint_scores": checkpoint_rows,
            "evaluation_scenes": scenes, "training_curves": curves, "trajectory_diagnostics": diagnostics, "case_sources": case_sources}


def _collect_scenes(base, directory, group, training_seed, evaluation, env, scenes, diagnostics, sources, cases, case_sources, *, selected_scene):
    for row in evaluation["episodes"]:
        scenes.append({"group": group, "training_seed": training_seed, **row})
        relative = directory / "evaluation" / row["trajectory_file"]
        path = base / relative
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != row["trajectory_sha256"]:
            raise ValueError("Trajectory checksum differs from evaluation metadata.")
        sources.append({"file": relative.as_posix(), "sha256": digest})
        with np.load(path, allow_pickle=False) as archive:
            z = {name: archive[name] for name in archive.files}
        if int(z["seed"]) != row["seed"]:
            raise ValueError("Trajectory scene seed differs from its label.")
        result = trajectory_diagnostics(z, map_size=env["map_size"])
        if result["steps"] != row["steps"]:
            raise ValueError("Trajectory length differs from evaluation metadata.")
        rates = z["coverage_count"][-1].astype(np.float64) / row["steps"]
        metrics = [rates.mean(), rates.sum() ** 2 / (len(rates) * np.square(rates).sum()) if rates.any() else 0.]
        if not np.allclose(metrics, [row["acs"], row["fairness"]], rtol=1e-6, atol=1e-7):
            raise ValueError("Recomputed final coverage metrics disagree.")
        diagnostics.append({"group": group, "training_seed": training_seed, "evaluation_seed": row["seed"], **result})
        if row["seed"] == selected_scene:
            filename = f"cases/{group}-seed{training_seed if training_seed is not None else 'rule'}-scene{row['seed']}.npz"
            cases.append({"group": group, "training_seed": training_seed, "evaluation_seed": row["seed"],
                          "acs": row["acs"], "fairness": row["fairness"], "trajectory_file": filename,
                          "trajectory_sha256": digest, **result})
            case_sources.append(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, help="JSON with commit, seeds, groups and relative run directories.")
    parser.add_argument("--output-dir", required=True, help="New folder for CSV/JSON and representative NPZ traces.")
    args = parser.parse_args()
    if Path(args.output_dir).exists():
        raise FileExistsError(f"Output directory already exists: {args.output_dir}")
    bundle = analyze_manifest(args.manifest)
    write_outputs(bundle, args.output_dir)
    print(json.dumps({"groups": bundle["group_scores"], "evaluation_scene_rows": len(bundle["evaluation_scenes"]),
                      "training_curve_rows": len(bundle["training_curves"]), "output": args.output_dir}, ensure_ascii=False))


if __name__ == "__main__":
    main()
