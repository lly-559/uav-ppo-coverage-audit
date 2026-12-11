"""Rebuild the communication results from episode records and 100-ms trajectories."""

import argparse
import csv
import json
from collections import defaultdict
from itertools import product
from math import isclose
from pathlib import Path
from statistics import fmean, stdev

import numpy as np


ROOT = Path(__file__).resolve().parent
GROUPS = ("mean_sampled", "attention_sampled", "uniform_random", "greedy")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_episodes(path, expected):
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = list(csv.DictReader(file))
    result = {}
    for row in rows:
        key = (row["group"], int(row["replicate"]), int(row["policy_seed"]),
               int(row["scene_seed"]), float(row["threshold_ms"]))
        if key in result:
            raise ValueError(f"Duplicate observation in {path.name}: {key}")
        result[key] = row
    if set(result) != expected:
        raise ValueError(f"Episode grid differs from the recorded protocol: {path}")
    return result


def groups_for(model_seeds, streams):
    models = list(product(GROUPS[:2], model_seeds, streams))
    return models + [("uniform_random", s, s) for s in streams] + [("greedy", 0, 0)]


def conditions(groups, scenes, deadlines):
    return {(*group, scene, deadline) for group, scene, deadline
            in product(groups, scenes, deadlines)}


def check(actual, recorded, field, tolerance=1e-12):
    if not isclose(float(actual), float(recorded), rel_tol=0, abs_tol=tolerance):
        raise ValueError(f"{field}: computed {actual}, archived {recorded}")


def metrics_by_unit(episodes, metrics, fixed_subset=False):
    """Give each trained model equal weight. Keep the rule-policy units explicit."""
    units = defaultdict(list)
    for (group, seed, _, scene, deadline), row in episodes.items():
        unit = scene if group == "greedy" or (group == "uniform_random" and fixed_subset) else seed
        for field in metrics:
            if row[field] != "":
                units[group, deadline, field, unit].append(float(row[field]))
    groups = defaultdict(list)
    for (group, deadline, field, _), values in units.items():
        groups[group, deadline, field].append(fmean(values))
    return {key: (fmean(values), stdev(values) if len(values) > 1 else None, len(values))
            for key, values in groups.items()}


def check_trajectory(data, rows, episodes):
    base = data["communication_success"]
    geometric = data["physical_coverage"]
    delay = data["link_delay_seconds"]
    if base.dtype != bool or base.shape != geometric.shape or base.shape != delay.shape:
        raise ValueError("Incompatible link arrays in archived trajectory")
    if np.any(base & ~geometric):
        raise ValueError("Successful baseline links outside geometric coverage")
    served100 = base.any(axis=1)
    for key, row in rows:
        _, _, stream, scene, deadline = key
        check(data["policy_seed"].item(), stream, "policy_seed")
        check(data["scene_seed"].item(), scene, "scene_seed")
        served_links = base & (delay < deadline / 1000)
        served = served_links.any(axis=1)
        rejected = base & ~served_links
        lost = served100 & ~served
        affected = rejected.any(axis=1)
        counts = {
            "baseline_success_link_count": base.sum(),
            "fixed_success_link_count": served_links.sum(),
            "baseline_served_poi_slot_count": served100.sum(),
            "fixed_served_poi_slot_count": served.sum(),
            "rejected_link_count": rejected.sum(),
            "rescued_rejected_link_count": (rejected & served[:, None, :]).sum(),
            "affected_poi_slot_count": affected.sum(),
            "rescued_affected_poi_slot_count": (affected & served).sum(),
            "lost_poi_slot_count": lost.sum(),
        }
        for field, value in counts.items():
            check(value, row[field], field)
        for field, numerator, denominator in (
            ("pure_link_lost_fraction", counts["rejected_link_count"], base.sum()),
            ("rescued_rejected_link_fraction", counts["rescued_rejected_link_count"], rejected.sum()),
            ("unique_poi_slot_lost_fraction", lost.sum(), served100.sum()),
        ):
            if denominator:
                check(numerator / denominator, row[field], field)
            elif row[field] != "":
                raise ValueError(f"{field} must be undefined when its denominator is zero")
        fixed = served.mean()
        rates = served.mean(axis=0)
        denom = rates.size * np.square(rates).sum()
        check(rates.sum() ** 2 / denom if denom else 0, row["fixed_fairness"], "fixed fairness")
        closed_acs = float(episodes[key]["acs"])
        check(episodes[key]["fairness"], row["closed_fairness"], "closed fairness")
        check(fixed, row["fixed_acs"], "fixed ACS")
        check(served100.mean(), row["baseline_acs"], "baseline ACS")
        check(episodes[(*key[:-1], 100.0)]["acs"], served100.mean(), "100 ms replay", 1e-6)
        check(closed_acs, row["closed_acs"], "matched closed-loop ACS")
        check(fixed - served100.mean(), row["direct_acs_delta"], "direct difference")
        check(closed_acs - fixed, row["feedback_acs_delta"], "feedback difference")


def write_summary(path, stats, archived):
    with archived.open(encoding="utf-8-sig", newline="") as file:
        original = {(r["group"], float(r["threshold_ms"])): r for r in csv.DictReader(file)}
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(("group", "deadline_ms", "metric", "mean", "sample_sd", "units"))
        for (group, deadline, field), (avg, sd, n) in sorted(stats.items()):
            reference = original[group, deadline]
            check(avg, reference[field + "_mean"], field)
            if sd is not None:
                check(sd, reference[field + "_std"], field)
            writer.writerow((group, int(deadline), field, avg, sd, n))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "derived")
    out = parser.parse_args().output
    closed_dir, fixed_dir = (ROOT / "raw" / name for name in ("closed", "fixed"))
    closed_protocol = read_json(closed_dir / "protocol.json")
    fixed_protocol = read_json(fixed_dir / "protocol.json")
    model_seeds = closed_protocol["training_seeds_per_learned_group"]
    deadlines = [round(t * 1000) for t in closed_protocol["thresholds_seconds"]]
    streams = closed_protocol["learned_policy_seeds"]
    closed_keys = conditions(groups_for(model_seeds, streams), closed_protocol["scene_seeds"], deadlines)
    episodes = load_episodes(closed_dir / "scores.csv", closed_keys)
    check(len(episodes), read_json(closed_dir / "status.json")["completed_episodes"], "completed episodes")
    for row in episodes.values():
        failed = 1 - int(row["successful_link_count"]) / int(row["geometric_link_count"])
        check(failed, row["failed_geometric_link_fraction"], "geometric link failure")
        check(row["steps"], closed_protocol["baseline_config"]["env"]["max_steps"], "episode steps")
    closed_stats = metrics_by_unit(episodes, ("acs", "fairness", "failed_geometric_link_fraction"))

    subset_groups = groups_for(model_seeds, [fixed_protocol["learned_and_random_policy_seed"]])
    fixed_keys = conditions(subset_groups, fixed_protocol["scenes"], fixed_protocol["thresholds_ms"])
    fixed = load_episodes(fixed_dir / "fixed_vs_closed.csv", fixed_keys)
    check(len(fixed), read_json(fixed_dir / "status.json")["linked_threshold_rows"], "offline conditions")
    by_path = defaultdict(list)
    for key, row in fixed.items():
        by_path[row["trajectory_file"]].append((key, row))
    check(len(by_path), fixed_protocol["baseline_rollouts"], "number of trajectories")
    for relative, rows in by_path.items():
        with np.load(fixed_dir / relative, allow_pickle=False) as data:
            check_trajectory(data, rows, episodes)
    fields = ("baseline_acs", "fixed_acs", "closed_acs", "pure_link_lost_fraction",
              "rescued_rejected_link_fraction", "unique_poi_slot_lost_fraction",
              "direct_acs_delta", "feedback_acs_delta")
    fixed_stats = metrics_by_unit(fixed, fields, fixed_subset=True)
    out.mkdir(exist_ok=True, parents=True)
    write_summary(out / "closed_summary.csv", closed_stats, closed_dir / "summary.csv")
    write_summary(out / "fixed_summary.csv", fixed_stats, fixed_dir / "summary.csv")
    table_rows = []
    for deadline in deadlines:
        values = [f"{closed_stats[group, deadline, 'acs'][0]:.3f}" for group in GROUPS]
        table_rows.append(" & ".join([str(deadline), *values]) + r" \\")
    rendered = "\n".join(table_rows)
    (out / "table_rows.tex").write_text(rendered + "\n", encoding="utf-8")
    if rendered not in (ROOT / "section.tex").read_text(encoding="utf-8"):
        raise ValueError("Printed table rows disagree with recomputed results")
    headline = {}
    for group in GROUPS[:2]:
        paired = []
        for model in model_seeds:
            deltas = [float(row["acs"]) - float(episodes[(*key[:-1], 100)]["acs"])
                      for key, row in episodes.items() if key[:2] == (group, model) and key[-1] == 4]
            paired.append(fmean(deltas))
        if max(paired) >= 0:
            raise ValueError(f"A trained model in {group} did not lose ACS at 4 ms")
        headline[group] = {
            "closed_failed_geometric_links_pct_15ms": closed_stats[group, 15, "failed_geometric_link_fraction"][0] * 100,
            "closed_acs_15ms_minus_100ms": closed_stats[group, 15, "acs"][0] - closed_stats[group, 100, "acs"][0],
            "closed_acs_4ms_minus_100ms_by_model": dict(zip(model_seeds, paired)),
            "fixed_rejected_links_with_other_service_pct_15ms": fixed_stats[group, 15, "rescued_rejected_link_fraction"][0] * 100,
            "fixed_lost_previously_served_slots_pct_15ms": fixed_stats[group, 15, "unique_poi_slot_lost_fraction"][0] * 100,
            "fixed_lost_previously_served_slots_pct_4ms": fixed_stats[group, 4, "unique_poi_slot_lost_fraction"][0] * 100,
        }
    (out / "manuscript_checks.json").write_text(json.dumps(headline, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {len(episodes)} closed-loop episodes, {len(by_path)} trajectories, "
          f"{len(fixed)} offline conditions and {len(table_rows)} manuscript rows.")


if __name__ == "__main__":
    main()
