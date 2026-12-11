"""Verify portable supplement archives and export nested statistics without Torch.

Formal runs have 70 evaluation jobs and 1400 scene episodes. Smoke archives can
be inspected explicitly, but remain ineligible for a performance report.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path, PurePosixPath

import numpy as np

from scripts.summarize_experiments import trajectory_diagnostics

GROUPS = ("mean", "attention", "mean_no_neighbors", "attention_no_neighbors")
METRICS = ("acs", "fairness")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _identity(row):
    return (row["kind"], row["group"], row["action_mode"], row.get("training_seed"),
            row.get("initialization_seed"), row.get("policy_seed"))


def _expected(plan):
    result = []
    for group in GROUPS:
        for seed in plan["training_seeds"]:
            result.append(("trained", group, "deterministic", seed, None, None))
            result.extend(("trained", group, "sampled", seed, None, p) for p in plan["policy_seeds"])
    result.append(("greedy", "greedy", "deterministic_rule", None, None, None))
    for group in ("mean", "attention"):
        for seed in plan["initialization_seeds"]:
            result.extend(("untrained", group, "sampled", None, seed, p) for p in plan["policy_seeds"])
    result.extend(("uniform_random", "uniform_random", "uniform_random", None, None, p)
                  for p in plan["policy_seeds"])
    return result


def _seed_lists(plan):
    for key in ("scene_seeds", "policy_seeds", "initialization_seeds", "training_seeds"):
        values = plan[key]
        if (not values or any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in values)
                or len(set(values)) != len(values)):
            raise ValueError(f"Invalid or duplicate {key}.")


def validate_protocol(plan, *, allow_smoke=False):
    _seed_lists(plan)
    smoke = plan.get("smoke") is True
    if smoke and not allow_smoke:
        raise ValueError("A smoke run cannot supply report results; use --allow-smoke only for diagnostics.")
    if plan.get("training_steps_added") != 0 or plan.get("eligible_for_report") is not (not smoke):
        raise ValueError("The declared training budget or report eligibility is inconsistent.")
    expected_lengths = (1, 1, 1, 1) if smoke else (20, 3, 3, 3)
    keys = ("scene_seeds", "policy_seeds", "initialization_seeds", "training_seeds")
    if tuple(len(plan[key]) for key in keys) != expected_lengths:
        raise ValueError("The formal protocol requires 20 scenes and 3 seeds at each replicate level.")
    if plan["training_seeds"] != ([42] if smoke else [42, 142, 242]):
        raise ValueError("The frozen training seed set differs from the declared experiment.")
    if (set(plan["scene_seeds"]) & (set(range(42, 342)) | set(range(10000, 10010)))
            or set(plan["policy_seeds"]) & {20000, 20001, 20002}
            or set(plan["initialization_seeds"]) & {42, 142, 242}):
        raise ValueError("New scene, policy and initialization seeds must exclude the previous experiment.")
    jobs = plan["jobs"]
    expected = _expected(plan)
    actual = [_identity(job) for job in jobs]
    if len(actual) != len(set(actual)) or set(actual) != set(expected):
        raise ValueError("Jobs do not cover the complete matched protocol exactly once.")
    if plan["job_count"] != len(jobs) or plan["scene_episode_count"] != len(jobs) * len(plan["scene_seeds"]):
        raise ValueError("The declared job count or scene episode count is incomplete.")
    if not smoke and (len(jobs) != 70 or plan["scene_episode_count"] != 1400):
        raise ValueError("A formal run must contain 70 jobs and 1400 scene episodes.")
    ids = [job["id"] for job in jobs]
    if len(ids) != len(set(ids)) or any(not name or "/" in name or "\\" in name or name in (".", "..") for name in ids):
        raise ValueError("Job IDs must be distinct safe directory names.")
    reference = jobs[0]["config"]
    for job in jobs:
        config = job["config"]
        if (job["scene_seeds"] != plan["scene_seeds"] or job["training_steps_added"] != 0
                or config["env"] != reference["env"]
                or config["env"]["max_steps"] != (3 if smoke else 256)):
            raise ValueError("All jobs must use the matched scene set, environment and step budget.")
        if job["kind"] != "greedy":
            model = config["model"]
            expected_extractor = "attention" if job["group"].startswith("attention") else "mean"
            if (config["agent"] != reference["agent"] or model["emb_dim"] != reference["model"]["emb_dim"]
                    or model.get("extractor", "mean") != expected_extractor
                    or model.get("use_neighbors", True) != (not job["group"].endswith("no_neighbors"))):
                raise ValueError("Model labels or matched PPO settings disagree.")


def _sample_statistics(values):
    scores = np.asarray(values, dtype=np.float64)
    return float(scores.mean()), float(scores.std(ddof=1)) if len(scores) > 1 else None


def aggregate_scores(scene_rows, plan):
    """Average repeats within models before estimating independent-model SD."""
    _seed_lists(plan)
    expected = set(_expected(plan))
    by_job = {}
    for row in scene_rows:
        identity = _identity(row)
        if identity not in expected:
            raise ValueError("An unexpected strategy or replicate was supplied.")
        scenes = by_job.setdefault(identity, {})
        if row["scene_seed"] in scenes:
            raise ValueError("Duplicate scene score for a policy replicate.")
        if any(not np.isfinite(row[m]) or not 0 <= row[m] <= 1 for m in METRICS):
            raise ValueError("Scores must be finite and between zero and one.")
        scenes[row["scene_seed"]] = row
    if set(by_job) != expected or any(set(v) != set(plan["scene_seeds"]) for v in by_job.values()):
        raise ValueError("A strategy, policy repeat or scene score is missing.")
    group_scores, replicates = [], []
    for kind, group, mode in dict.fromkeys(key[:3] for key in _expected(plan)):
        identities = [key for key in _expected(plan) if key[:3] == (kind, group, mode)]
        if kind == "trained":
            axis, seed_values, slot = "training_seed", plan["training_seeds"], 3
        elif kind == "untrained":
            axis, seed_values, slot = "initialization_seed", plan["initialization_seeds"], 4
        elif kind == "uniform_random":
            axis, seed_values, slot = "policy_seed", plan["policy_seeds"], 5
        else:
            axis, seed_values, slot = "scene_seed", plan["scene_seeds"], None
        selected = []
        for seed in seed_values:
            if slot is None:
                records = [by_job[identities[0]][seed]]
            else:
                records = [by_job[key][scene] for key in identities if key[slot] == seed
                           for scene in plan["scene_seeds"]]
            replicate = {"kind": kind, "group": group, "action_mode": mode,
                         "replicate_axis": axis, "replicate_seed": seed,
                         "training_seed": seed if axis == "training_seed" else None,
                         "initialization_seed": seed if axis == "initialization_seed" else None,
                         "policy_seed": seed if axis == "policy_seed" else None,
                         "scene_seed": seed if axis == "scene_seed" else None,
                         "scene_policy_observation_count": len(records)}
            for metric in METRICS:
                replicate[metric + "_mean"] = float(np.mean([r[metric] for r in records]))
            selected.append(replicate)
            replicates.append(replicate)
        scope = {"training_seed": "independent training models after averaging scenes and policy repeats",
                 "initialization_seed": "untrained initialization models after averaging scenes and policy repeats; no training",
                 "policy_seed": "uniform random policy repeats after averaging scenes; no training",
                 "scene_seed": "evaluation scenes for one deterministic rule; no training"}[axis]
        score = {"kind": kind, "group": group, "action_mode": mode, "replicate_axis": axis,
                 "replicate_count": len(selected), "std_ddof": 1, "dispersion_scope": scope,
                 "training_seed_count": len(seed_values) if kind == "trained" else 0,
                 "initialization_seed_count": len(seed_values) if kind == "untrained" else 0,
                 "policy_repeat_count": len(plan["policy_seeds"]) if mode in ("sampled", "uniform_random") else 0,
                 "evaluation_scene_count_per_policy": len(plan["scene_seeds"])}
        for metric in METRICS:
            score[metric + "_mean"], score[metric + "_std"] = _sample_statistics([r[metric + "_mean"] for r in selected])
        group_scores.append(score)
    lookup = {(r["group"], r["action_mode"], r["training_seed"]): r
              for r in replicates if r["kind"] == "trained"}
    paired, paired_groups = [], []
    for group in GROUPS:
        rows = []
        for seed in plan["training_seeds"]:
            row = {"group": group, "training_seed": seed}
            for metric in METRICS:
                deterministic = lookup[group, "deterministic", seed][metric + "_mean"]
                sampled = lookup[group, "sampled", seed][metric + "_mean"]
                row.update({metric + "_deterministic_mean": deterministic,
                            metric + "_sampled_mean": sampled, metric + "_delta": sampled - deterministic})
            rows.append(row)
        paired.extend(rows)
        result = {"group": group, "training_seed_count": len(rows), "std_ddof": 1}
        for metric in METRICS:
            result[metric + "_delta_mean"], result[metric + "_delta_std_across_training_seeds"] = _sample_statistics([r[metric + "_delta"] for r in rows])
        paired_groups.append(result)
    scores = {(r["kind"], r["group"], r["action_mode"]): r for r in group_scores}
    independent = []
    for group in ("mean", "attention"):
        trained, untrained = scores["trained", group, "sampled"], scores["untrained", group, "sampled"]
        row = {"group": group, "comparison": "independent populations; no seed pairing",
               "trained_n": trained["replicate_count"], "untrained_initialization_n": untrained["replicate_count"]}
        for metric in METRICS:
            row[metric + "_trained_minus_untrained"] = trained[metric + "_mean"] - untrained[metric + "_mean"]
        independent.append(row)
    return {"group_scores": group_scores, "replicate_scores": replicates,
            "paired_training_deltas": paired, "paired_group_deltas": paired_groups,
            "independent_control_differences": independent}


def _relative(root, name):
    posix = PurePosixPath(name)
    if (not name or "\\" in name or ":" in name or posix.is_absolute()
            or any(p in (".", "..") for p in posix.parts)):
        raise ValueError("Artifact paths must be safe relative paths.")
    target = (root / Path(*posix.parts)).resolve()
    if not target.is_relative_to(root):
        raise ValueError("Artifact paths must stay relative to the run directory.")
    return target


def _verify_artifacts(root):
    path = root / "artifact-manifest.json"
    manifest = _read(path)
    hashes = manifest["sha256"]
    if not manifest.get("manifest_excludes_itself") or "artifact-manifest.json" in hashes:
        raise ValueError("Invalid artifact manifest self-exclusion.")
    for name, expected in hashes.items():
        target = _relative(root, name)
        if not target.is_file() or sha256(target) != expected:
            raise ValueError(f"Artifact checksum differs or file is missing: {name}")
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()
              and p != path}
    if set(hashes) != actual:
        raise ValueError("The artifact manifest does not cover every run file exactly once.")
    return hashes


def analyze_run(path, *, allow_smoke=False):
    root = Path(path).resolve()
    hashes = _verify_artifacts(root)
    plan, status = _read(root / "plan.json"), _read(root / "status.json")
    validate_protocol(plan, allow_smoke=allow_smoke)
    if (status["status"] != "complete" or status["planned_jobs"] != plan["job_count"]
            or status["training_steps_added"] != 0
            or status["eligible_for_report"] != plan["eligible_for_report"]):
        raise ValueError("The run has not completed the declared protocol.")
    completed = status["completed_jobs"]
    by_id = {r["id"]: r for r in completed}
    if len(by_id) != len(completed) or set(by_id) != {j["id"] for j in plan["jobs"]}:
        raise ValueError("Completed jobs are missing or duplicated.")
    scenes, diagnostics = [], []
    initialized_hashes = {}
    for job in plan["jobs"]:
        directory = root / "jobs" / job["id"]
        if _read(root / "job-specs" / (job["id"] + ".json")) != job:
            raise ValueError("The persisted job spec differs from the frozen plan.")
        if _read(directory / "process.json").get("exit_code") != 0:
            raise ValueError("An evaluation process did not exit successfully.")
        evaluation_path = directory / "evaluation/evaluation.json"
        digest = sha256(evaluation_path)
        verified = _read(directory / "worker-verification.json")
        if (digest != by_id[job["id"]]["evaluation_sha256"]
                or verified["evaluation_sha256"] != digest
                or verified["trajectory_count"] != len(plan["scene_seeds"])
                or by_id[job["id"]]["trajectory_count"] != len(plan["scene_seeds"])):
            raise ValueError("Completion verification disagrees with the evaluation artifact.")
        payload = _read(evaluation_path)
        evaluation = payload["evaluation"]
        if (payload["evaluation_config"] != job["config"] or evaluation["seeds"] != plan["scene_seeds"]
                or evaluation["action_mode"] != job["action_mode"]
                or evaluation.get("policy_seed") != job["policy_seed"]
                or evaluation["max_steps"] != job["config"]["env"]["max_steps"]):
            raise ValueError("Recorded evaluation differs from its job configuration.")
        if job["kind"] == "trained" and payload["checkpoint"]["sha256"] != job["checkpoint_sha256"]:
            raise ValueError("A trained evaluation did not use its frozen checkpoint.")
        if job["kind"] in ("untrained", "uniform_random"):
            policy = payload["policy"]
            if (policy["training_seed"] is not None or policy["training_steps"] != 0
                    or policy["initialization_seed"] != job["initialization_seed"]
                    or payload["training_config_from_checkpoint"] is not None):
                raise ValueError("An untrained control is incorrectly labeled as trained.")
            if job["kind"] == "untrained":
                actual = sha256(directory / "initialized.pt")
                if actual != payload["checkpoint"]["sha256"]:
                    raise ValueError("An untrained checkpoint checksum differs.")
                initialized_hashes.setdefault((job["group"], job["initialization_seed"]), set()).add(actual)
        episodes = payload["episodes"]
        if [row["seed"] for row in episodes] != plan["scene_seeds"]:
            raise ValueError("Recorded episode seeds are missing, duplicated or out of order.")
        for row in episodes:
            relative = "jobs/" + job["id"] + "/evaluation/" + row["trajectory_file"]
            trace = _relative(root, relative)
            if not trace.is_relative_to((directory / "evaluation").resolve()):
                raise ValueError("Trajectory must be relative to its evaluation directory.")
            if relative not in hashes or hashes[relative] != row["trajectory_sha256"]:
                raise ValueError("Trajectory checksum differs from its evaluation metadata.")
            with np.load(trace, allow_pickle=False) as archive:
                z = {key: archive[key] for key in archive.files}
            if np.asarray(z["seed"]).shape != () or int(z["seed"]) != row["seed"]:
                raise ValueError("Trajectory scene seed differs from its label.")
            behavior = trajectory_diagnostics(z, map_size=job["config"]["env"]["map_size"])
            if behavior["steps"] != row["steps"] or row["steps"] > evaluation["max_steps"]:
                raise ValueError("Trajectory length differs from the recorded step budget.")
            if z["coverage_count"][0].any() or np.any(z["coverage_count"] < 0):
                raise ValueError("Coverage counts must start at zero and stay nonnegative.")
            rates = z["coverage_count"][-1].astype(np.float64) / row["steps"]
            metrics = {"acs": float(rates.mean()), "fairness": float(rates.sum()**2 / (len(rates)*np.square(rates).sum())) if rates.any() else 0.}
            if not all(np.isclose(metrics[m], row[m], rtol=1e-6, atol=1e-7) for m in METRICS):
                raise ValueError("Recomputed final coverage metrics disagree with recorded scores.")
            if (not np.isclose(behavior["min_remaining_energy_j"], row["min_remaining_energy_j"])
                    or behavior["any_uav_depleted"] != row["any_uav_depleted"]):
                raise ValueError("Recomputed energy diagnostics disagree with metadata.")
            identity = {"job_id": job["id"], "kind": job["kind"], "group": job["group"],
                        "action_mode": job["action_mode"], "training_seed": job["training_seed"],
                        "initialization_seed": job["initialization_seed"], "policy_seed": job["policy_seed"],
                        "scene_seed": row["seed"]}
            scenes.append({**identity, **metrics, "steps": row["steps"],
                           "trajectory_file": relative, "trajectory_sha256": row["trajectory_sha256"]})
            diagnostics.append({**identity, **behavior})
        for metric in METRICS:
            if not np.isclose(payload["summary"][metric + "_mean"], np.mean([r[metric] for r in scenes[-len(episodes):]]), rtol=1e-6, atol=1e-7):
                raise ValueError("Recomputed episode summary differs from recorded summary.")
    result = aggregate_scores(scenes, plan)
    result.update(evaluation_scenes=scenes, trajectory_diagnostics=diagnostics)
    result["summary"] = {
        "schema_version": 1, "experiment": "task2_held_out_execution_and_untrained_controls",
        "eligible_for_report": plan["eligible_for_report"], "smoke": plan["smoke"],
        "training_steps_added": 0, "job_count": plan["job_count"], "scene_episode_count": len(scenes),
        "scene_seeds": plan["scene_seeds"], "policy_seeds": plan["policy_seeds"],
        "training_seeds": plan["training_seeds"], "initialization_seeds": plan["initialization_seeds"],
        "matched_environment": plan["jobs"][0]["config"]["env"],
        "groups": result["group_scores"], "paired_group_deltas": result["paired_group_deltas"],
        "independent_control_differences": result["independent_control_differences"],
        "untrained_checkpoint_digests_per_initialization": [
            {"group": key[0], "initialization_seed": key[1], "distinct_serialized_sha256": sorted(values)}
            for key, values in sorted(initialized_hashes.items())],
        "provenance": {"analysis_source_sha256": sha256(__file__),
                       "trajectory_analysis_source_sha256": sha256(Path(__file__).with_name("summarize_experiments.py")),
                       "artifact_manifest_sha256": sha256(root / "artifact-manifest.json"),
                       "source_sha256": hashes, "numpy": np.__version__},
        "limits": ["Training, initialization, policy and scene SD estimate different sources of variation.",
                   "Trained and untrained populations are compared without pairing their seed numbers.",
                   "Sampled-minus-deterministic deltas pair the same trained checkpoint.",
                   "New scene seeds change initial positions; they are not new map layouts or network sizes.",
                   "Behavior diagnostics are descriptive and cannot establish a causal PPO or attention defect.",
                   "No new training, tuning or checkpoint selection was performed."],
    }
    return result


def write_outputs(bundle, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    for name in ("group_scores", "replicate_scores", "evaluation_scenes", "paired_training_deltas", "trajectory_diagnostics"):
        rows = bundle[name]
        with (output / (name + ".csv")).open("x", newline="", encoding="utf-8") as handle:
            if rows:
                fields = list(dict.fromkeys(key for row in rows for key in row))
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
    with (output / "summary.json").open("x", encoding="utf-8") as handle:
        json.dump(bundle["summary"], handle, indent=2, ensure_ascii=False, allow_nan=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--allow-smoke", action="store_true", help="Inspect smoke output; never report its performance.")
    args = parser.parse_args()
    if Path(args.output_dir).exists():
        raise FileExistsError(args.output_dir)
    bundle = analyze_run(args.run_dir, allow_smoke=args.allow_smoke)
    write_outputs(bundle, args.output_dir)
    print(json.dumps({"eligible_for_report": bundle["summary"]["eligible_for_report"],
                      "scene_episodes": len(bundle["evaluation_scenes"]), "output": args.output_dir}))


if __name__ == "__main__":
    main()
