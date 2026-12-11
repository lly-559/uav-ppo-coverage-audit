"""Run held-out frozen-policy and untrained-policy controls without training.

The input JSON has ``models`` entries with group, training_seed, and absolute
config/checkpoint paths. Use --plan-only to inspect the 70-job protocol without
writing files or importing Torch. --smoke runs all policy types on one scene
for three steps; smoke outputs are explicitly ineligible for report results.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from policies.actor_initialization import initialize_actor, selected_actor_init_scale


GROUPS = ("mean", "attention", "mean_no_neighbors", "attention_no_neighbors")
TRAINING_SEEDS = (42, 142, 242)


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_write(path, value):
    with Path(path).open("x", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)


def _absolute(path, *, must_exist=True):
    result = Path(path).expanduser()
    if not result.is_absolute():
        raise ValueError(f"An explicit absolute path is required: {path}")
    result = result.resolve()
    if must_exist and not result.exists():
        raise FileNotFoundError(result)
    return result


def _config(path):
    text = Path(path).read_text(encoding="utf-8-sig")
    if Path(path).suffix.lower() == ".json":
        return json.loads(text)
    import yaml
    return yaml.safe_load(text)


def _seeds(values, label, *, excluded=()):
    values = list(values)
    if (not values or any(isinstance(v, bool) or not isinstance(v, int) or v < 0 for v in values)
            or len(set(values)) != len(values) or set(values).intersection(excluded)):
        raise ValueError(f"{label} must be distinct nonnegative integers outside prior seed sets.")
    return values


def _provenance(repo):
    git = {"commit": None, "dirty": None, "status": None}
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, text=True,
            stderr=subprocess.DEVNULL, timeout=10,
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=repo, text=True,
            stderr=subprocess.DEVNULL, timeout=10,
        )
        git = {"commit": commit, "dirty": bool(status.strip()), "status": status}
    except (OSError, subprocess.SubprocessError):
        pass
    sources = {}
    for folder in ("agents", "envs", "extractors", "transformers", "physics", "policies", "scripts"):
        for path in sorted((repo / folder).glob("*.py")):
            sources[path.relative_to(repo).as_posix()] = sha256_file(path)
    return {"git": git, "source_sha256": sources,
            "runner_sha256": sha256_file(repo / "scripts/run_task2_supplement.py")}


def build_plan(trained_manifest, greedy_config, output_dir, repo_root, python,
               *, scene_seeds=range(10010, 10030), policy_seeds=(20003, 20004, 20005),
               init_seeds=(342, 442, 542), device="cpu", smoke=False):
    """Validate a complete matched protocol in memory; never create outputs."""
    manifest_path = _absolute(trained_manifest)
    greedy_path = _absolute(greedy_config)
    repo = _absolute(repo_root)
    executable = _absolute(python)
    output = _absolute(output_dir, must_exist=False)
    if output.exists():
        raise FileExistsError(f"Refusing to reuse an output directory: {output}")
    scenes = _seeds(scene_seeds, "scene_seeds", excluded=range(10000, 10010))
    policies = _seeds(policy_seeds, "policy_seeds", excluded=(20000, 20001, 20002))
    initializations = _seeds(init_seeds, "initialization_seeds", excluded=TRAINING_SEEDS)
    if len(policies) < 3 or len(initializations) < 3:
        raise ValueError("The formal protocol requires at least three policy and initialization seeds.")
    if set(scenes).intersection(TRAINING_SEEDS) or set(scenes).intersection(initializations):
        raise ValueError("Scene seeds must be separate from training and initialization seeds.")
    rows = json.loads(manifest_path.read_text(encoding="utf-8-sig"))["models"]
    keys = [(r["group"], r["training_seed"]) for r in rows]
    expected = {(g, s) for g in GROUPS for s in TRAINING_SEEDS}
    if len(keys) != 12 or set(keys) != expected:
        raise ValueError("Manifest requires each of four groups and three training seeds exactly once.")
    files = {str(manifest_path): sha256_file(manifest_path), str(greedy_path): sha256_file(greedy_path)}
    models = {}
    reference = None
    for row in rows:
        config_path, checkpoint = _absolute(row["config"]), _absolute(row["checkpoint"])
        config = _config(config_path)
        group = row["group"]
        extractor = "attention" if group.startswith("attention") else "mean"
        neighbors = not group.endswith("no_neighbors")
        if (config["model"].get("extractor", "mean") != extractor
                or config["model"].get("use_neighbors", True) != neighbors):
            raise ValueError(f"Config does not match model group {group}.")
        matched = {"env": config["env"], "agent": config["agent"],
                   "emb_dim": config["model"]["emb_dim"]}
        if reference is not None and matched != reference:
            raise ValueError("All groups must use identical environment, PPO and embedding settings.")
        reference = matched
        files[str(config_path)], files[str(checkpoint)] = sha256_file(config_path), sha256_file(checkpoint)
        if (row.get("checkpoint_sha256") is not None
                and row["checkpoint_sha256"] != files[str(checkpoint)]):
            raise ValueError(f"Checkpoint differs from its historical SHA256: {checkpoint}")
        models[(group, row["training_seed"])] = {
            "config": config, "config_path": str(config_path), "checkpoint": str(checkpoint),
            "checkpoint_sha256": files[str(checkpoint)],
        }
    greedy = _config(greedy_path)
    if greedy["env"] != reference["env"]:
        raise ValueError("Greedy rule must use the same physical environment.")
    if smoke:
        scenes, policies, initializations = scenes[:1], policies[:1], initializations[:1]
    jobs = []

    def add(kind, group, config, *, training_seed=None, initialization_seed=None,
            action_mode="sampled", policy_seed=None, checkpoint=None, checkpoint_sha256=None):
        config = copy.deepcopy(config)
        if smoke:
            config["env"]["max_steps"] = 3
        label = f"train{training_seed}" if training_seed is not None else (
            f"init{initialization_seed}" if initialization_seed is not None else "no-training")
        identifier = f"{kind}-{group}-{label}-{action_mode}"
        if policy_seed is not None:
            identifier += f"-policy{policy_seed}"
        directory = output / "jobs" / identifier
        jobs.append({
            "id": identifier, "kind": kind, "group": group,
            "training_seed": training_seed, "initialization_seed": initialization_seed,
            "policy_seed": policy_seed, "action_mode": action_mode, "config": config,
            "checkpoint": checkpoint, "checkpoint_sha256": checkpoint_sha256,
            "scene_seeds": scenes, "device": device, "training_steps_added": 0,
            "job_dir": str(directory), "output_dir": str(directory / "evaluation"),
        })

    for group in GROUPS:
        for seed in (TRAINING_SEEDS[:1] if smoke else TRAINING_SEEDS):
            model = models[(group, seed)]
            for policy in [None, *policies]:
                add("trained", group, model["config"], training_seed=seed,
                    action_mode="deterministic" if policy is None else "sampled", policy_seed=policy,
                    checkpoint=model["checkpoint"], checkpoint_sha256=model["checkpoint_sha256"])
    add("greedy", "greedy", greedy, action_mode="deterministic_rule")
    for group in ("mean", "attention"):
        for seed in initializations:
            config = copy.deepcopy(models[(group, 42)]["config"])
            config["seed"] = seed
            for policy in policies:
                add("untrained", group, config, initialization_seed=seed, policy_seed=policy)
    for policy in policies:
        add("uniform_random", "uniform_random", models[("mean", 42)]["config"],
            action_mode="uniform_random", policy_seed=policy)
    return {
        "schema_version": 1, "experiment": "task2_held_out_execution_and_untrained_controls",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "training_steps_added": 0, "smoke": smoke, "eligible_for_report": not smoke,
        "scene_seeds": scenes, "policy_seeds": policies, "initialization_seeds": initializations,
        "training_seeds": list(TRAINING_SEEDS[:1] if smoke else TRAINING_SEEDS),
        "job_count": len(jobs), "scene_episode_count": len(jobs) * len(scenes),
        "repo_root": str(repo), "python": str(executable), "output_dir": str(output),
        "input_sha256": files, "provenance": _provenance(repo), "jobs": jobs,
        "limits": ["No new training or model selection is performed.",
                   "Initialization seeds of untrained policies are not training seeds.",
                   "Policy repeats and scenes are not independent training replicates.",
                   "Uniform random samples independent physical speed and heading uniformly."],
    }


def verify_inputs(plan):
    for path, expected in plan["input_sha256"].items():
        if sha256_file(path) != expected:
            raise ValueError(f"An input changed after protocol creation: {path}")
    repo = Path(plan["repo_root"])
    for name, expected in plan["provenance"]["source_sha256"].items():
        if sha256_file(repo / name) != expected:
            raise ValueError(f"Source changed after protocol creation: {name}")


def execute_logged(command, cwd, job_dir):
    """Run an argument vector without a shell; retain failure evidence."""
    directory = Path(job_dir)
    directory.mkdir(exist_ok=False)
    record = {"command": list(command), "cwd": str(cwd),
              "started_utc": datetime.now(timezone.utc).isoformat(), "exit_code": None}
    _json_write(directory / "command.json", record)
    with (directory / "stdout.log").open("x", encoding="utf-8") as stdout:
        with (directory / "stderr.log").open("x", encoding="utf-8") as stderr:
            try:
                process = subprocess.run(command, cwd=cwd, stdout=stdout, stderr=stderr, check=False)
                record["exit_code"] = process.returncode
            except OSError as exc:
                record.update(exit_code=-1, launch_error=str(exc))
                stderr.write(str(exc))
    record["finished_utc"] = datetime.now(timezone.utc).isoformat()
    _json_write(directory / "process.json", record)
    return record


def verify_evaluation(job, directory):
    directory = Path(directory).resolve()
    payload = json.loads((directory / "evaluation.json").read_text(encoding="utf-8"))
    if (payload["evaluation"]["seeds"] != job["scene_seeds"]
            or payload["evaluation"]["action_mode"] != job["action_mode"]
            or payload["evaluation_config"]["env"] != job["config"]["env"]):
        raise ValueError("Recorded evaluation does not match the declared job.")
    if job["policy_seed"] is not None and payload["evaluation"].get("policy_seed") != job["policy_seed"]:
        raise ValueError("Recorded policy seed does not match the declared job.")
    if job["kind"] == "trained" and payload["checkpoint"]["sha256"] != job["checkpoint_sha256"]:
        raise ValueError("Evaluation did not use the frozen input checkpoint.")
    if [row["seed"] for row in payload["episodes"]] != job["scene_seeds"]:
        raise ValueError("Evaluation episodes are missing, duplicated or out of order.")
    for row in payload["episodes"]:
        if any(not math.isfinite(row[key]) or not 0 <= row[key] <= 1 for key in ("acs", "fairness")):
            raise ValueError("Evaluation metrics must be finite and between zero and one.")
        trace = (directory / row["trajectory_file"]).resolve()
        if not trace.is_relative_to(directory) or sha256_file(trace) != row["trajectory_sha256"]:
            raise ValueError("A trajectory is missing, outside its directory, or has changed.")
    if job["kind"] in ("uniform_random", "untrained"):
        policy = payload["policy"]
        if (policy["training_seed"] is not None or policy["training_steps"] != 0
                or policy["initialization_seed"] != job["initialization_seed"]):
            raise ValueError("An untrained control was incorrectly labeled as trained.")
        if job["kind"] == "untrained":
            checkpoint = Path(job["job_dir"]) / "initialized.pt"
            if sha256_file(checkpoint) != payload["checkpoint"]["sha256"]:
                raise ValueError("The retained untrained checkpoint differs from its evaluation.")
    return {"evaluation_sha256": sha256_file(directory / "evaluation.json"),
            "trajectory_count": len(payload["episodes"])}


def _evaluate_uniform(job):
    import platform
    import gymnasium
    import numpy as np
    from envs.uav_coverage_env import make_env
    from scripts.evaluation_records import TrajectoryRecorder, collect_provenance, summarize_episodes

    output = Path(job["output_dir"])
    output.mkdir(exist_ok=False)
    env = make_env(job["config"]["env"])
    provenance = collect_provenance({"python": platform.python_version(), "numpy": np.__version__,
                                     "gymnasium": gymnasium.__version__})
    rows = []
    for seed in job["scene_seeds"]:
        sampling_seed = int(np.random.SeedSequence([job["policy_seed"], seed]).generate_state(
            1, dtype=np.uint64)[0])
        random = np.random.default_rng(sampling_seed)
        env.reset(seed=seed)
        trace = TrajectoryRecorder(seed, env.poi_pos)
        trace.append_state(env.uav_pos, env.energy, env.cover_count)
        steps, done = 0, False
        while not done:
            normalized = random.uniform(-1.0, 1.0, size=(env.uav_num, 2)).astype(np.float32)
            action = np.column_stack(((normalized[:, 0] + 1) * 0.5 * env.max_speed,
                                      normalized[:, 1] * np.pi)).astype(np.float32)
            _, rewards, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            steps += 1
            trace.append_step(normalized, action, rewards, info, terminated, truncated)
            trace.append_state(env.uav_pos, env.energy, env.cover_count)
        name = f"trajectory_seed_{seed}.npz"
        trace.save(output / name)
        rows.append({"seed": seed, "sampling_seed": sampling_seed,
                     "acs": float(info["acs"]), "fairness": float(info["fairness"]),
                     "steps": steps, "terminated": bool(terminated), "truncated": bool(truncated),
                     "min_remaining_energy_j": float(env.energy.min()),
                     "any_uav_depleted": bool(np.any(env.energy <= 0)),
                     "trajectory_file": name, "trajectory_sha256": sha256_file(output / name)})
    provenance["finished_utc"] = datetime.now(timezone.utc).isoformat()
    summary = summarize_episodes(rows)
    summary["dispersion_scope"] = "evaluation scenes for one uniform random policy seed; no training seed"
    _json_write(output / "evaluation.json", {
        "schema_version": 1, "checkpoint": None, "training_config_from_checkpoint": None,
        "evaluation_config": job["config"],
        "policy": {"type": "uniform_random", "trainable": False, "training_seed": None,
                   "initialization_seed": None, "training_steps": 0,
                   "distribution": "independent uniform speed [0,max_speed] and heading [-pi,pi]"},
        "evaluation": {"seeds": job["scene_seeds"], "device": "cpu", "action_mode": "uniform_random",
                       "policy_seed": job["policy_seed"], "max_steps": env.max_steps,
                       "sampling_seed_derivation": "numpy.SeedSequence([policy_seed, scene_seed]).generate_state(1, dtype=uint64)[0]"},
        "episodes": rows, "summary": summary, "provenance": provenance,
        "trajectory_units": {"positions_m": "metres", "energy_j": "joules",
                             "actions_m_s_rad": ["metres/second", "radians"],
                             "coverage_count": "successfully covered time slots per PoI",
                             "link_rate_bps": "bits/second", "link_delay_seconds": "seconds"},
    })


def run_worker(job):
    """Execute one declared evaluation; never call train() or update()."""
    if Path(job["output_dir"]).exists():
        raise FileExistsError(job["output_dir"])
    if job["kind"] == "uniform_random":
        _evaluate_uniform(job)
    elif job["kind"] == "greedy":
        from scripts.evaluate_rule import evaluate_rule
        evaluate_rule(job["config"], seeds=job["scene_seeds"], output_dir=job["output_dir"])
    else:
        import torch
        from agents import PPOAgent
        from scripts.evaluate import evaluate
        torch.set_num_threads(1)
        checkpoint = job.get("checkpoint")
        if job["kind"] == "untrained":
            checkpoint = str(Path(job["job_dir"]) / "initialized.pt")
            if Path(checkpoint).exists():
                raise FileExistsError(checkpoint)
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(job["initialization_seed"])
                config = job["config"]
                agent = PPOAgent(**config["agent"], emb_dim=config["model"]["emb_dim"],
                                 extractor_type=config["model"]["extractor"],
                                 use_neighbors=config["model"].get("use_neighbors", True), device="cpu")
                initialize_actor(agent, selected_actor_init_scale(config))
            torch.save({"state_dict": agent.state_dict(), "config": config,
                        "initialization_seed": job["initialization_seed"], "training_steps": 0}, checkpoint)
        elif sha256_file(checkpoint) != job["checkpoint_sha256"]:
            raise ValueError("Frozen checkpoint changed before evaluation.")
        before = sha256_file(checkpoint)
        evaluate(job["config"], checkpoint, seeds=job["scene_seeds"], device=job["device"],
                 output_dir=job["output_dir"], action_mode=job["action_mode"], policy_seed=job["policy_seed"])
        if sha256_file(checkpoint) != before:
            raise ValueError("Evaluation changed its checkpoint.")
        if job["kind"] == "untrained":
            path = Path(job["output_dir"]) / "evaluation.json"
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["initialization_config_from_checkpoint"] = payload["training_config_from_checkpoint"]
            payload["training_config_from_checkpoint"] = None
            payload["policy"] = {"type": "untrained_" + job["group"], "trainable": True,
                                 "training_seed": None, "initialization_seed": job["initialization_seed"],
                                 "training_steps": 0}
            # This is the worker's new artifact, before the parent records its hash.
            path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    verification = verify_evaluation(job, Path(job["output_dir"]))
    _json_write(Path(job["job_dir"]) / "worker-verification.json", verification)


def run_plan(plan):
    verify_inputs(plan)
    output = Path(plan["output_dir"])
    output.mkdir(exist_ok=False)
    (output / "jobs").mkdir()
    (output / "job-specs").mkdir()
    _json_write(output / "plan.json", plan)
    status = {"status": "running", "training_steps_added": 0, "completed_jobs": [],
              "planned_jobs": len(plan["jobs"]), "eligible_for_report": plan["eligible_for_report"]}
    exit_code = 0
    try:
        for index, job in enumerate(plan["jobs"], 1):
            verify_inputs(plan)
            spec = output / "job-specs" / (job["id"] + ".json")
            _json_write(spec, job)
            command = [plan["python"], "-m", "scripts.run_task2_supplement", "--worker", str(spec)]
            print(f"[{index}/{len(plan['jobs'])}] {job['id']}", flush=True)
            record = execute_logged(command, plan["repo_root"], Path(job["job_dir"]))
            if record["exit_code"] != 0:
                status.update(status="failed", failed_job=job["id"], child_exit_code=record["exit_code"])
                exit_code = 1
                break
            verification = verify_evaluation(job, Path(job["output_dir"]))
            status["completed_jobs"].append({"id": job["id"], **verification})
        else:
            verify_inputs(plan)
            status["status"] = "complete"
    except Exception as exc:
        status.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        exit_code = 1
    finally:
        status["finished_utc"] = datetime.now(timezone.utc).isoformat()
        _json_write(output / "status.json", status)
        _json_write(output / "artifact-manifest.json", {
            "sha256": {path.relative_to(output).as_posix(): sha256_file(path)
                       for path in sorted(output.rglob("*")) if path.is_file()},
            "manifest_excludes_itself": True,
        })
    return exit_code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", help=argparse.SUPPRESS)
    parser.add_argument("--trained-manifest")
    parser.add_argument("--greedy-config")
    parser.add_argument("--output-dir")
    parser.add_argument("--repo-root")
    parser.add_argument("--python")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--scene-seeds", nargs="+", type=int, default=list(range(10010, 10030)))
    parser.add_argument("--policy-seeds", nargs="+", type=int, default=[20003, 20004, 20005])
    parser.add_argument("--init-seeds", nargs="+", type=int, default=[342, 442, 542])
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.worker:
        run_worker(json.loads(_absolute(args.worker).read_text(encoding="utf-8")))
        return 0
    if any(getattr(args, name) is None for name in
           ("trained_manifest", "greedy_config", "output_dir", "repo_root", "python")):
        parser.error("Explicit --trained-manifest, --greedy-config, --output-dir, --repo-root and --python are required.")
    plan = build_plan(args.trained_manifest, args.greedy_config, args.output_dir, args.repo_root,
                      args.python, scene_seeds=args.scene_seeds, policy_seeds=args.policy_seeds,
                      init_seeds=args.init_seeds, device=args.device, smoke=args.smoke)
    if args.plan_only:
        print(json.dumps(plan, ensure_ascii=False, indent=2, allow_nan=False))
        return 0
    return run_plan(plan)


if __name__ == "__main__":
    sys.exit(main())
