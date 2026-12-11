"""Two held-out execution/control comparisons from verified NumPy-only summaries."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path

# Respect the task cache location even when this entry point is run directly.
os.environ.setdefault("MPLCONFIGDIR", str(Path(__file__).resolve().parents[2] / "tmp/matplotlib"))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

GROUPS = ("mean", "attention", "mean_no_neighbors", "attention_no_neighbors")
LABELS = {"mean": "Mean\n+ neighbors", "attention": "Attention\n+ neighbors",
          "mean_no_neighbors": "Mean\nneighbors\nhidden", "attention_no_neighbors": "Attention\nneighbors\nhidden"}
COLORS = {"deterministic": "#0072B2", "sampled": "#D55E00"}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _rows(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _save(fig, output, name, smoke):
    if smoke:
        fig.text(.5, .5, "SMOKE  NOT REPORT RESULTS", fontsize=24, color="#990000",
                 alpha=.22, rotation=18, ha="center", va="center", weight="bold")
    fig.savefig(output / (name + ".png"), dpi=300, bbox_inches="tight")
    fig.savefig(output / (name + ".pdf"), bbox_inches="tight", metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def _controls(groups, output, summary):
    keys = [("trained", "mean", "sampled"), ("untrained", "mean", "sampled"),
            ("trained", "attention", "sampled"), ("untrained", "attention", "sampled"),
            ("uniform_random", "uniform_random", "uniform_random"),
            ("greedy", "greedy", "deterministic_rule")]
    labels = ["Trained\nMean", "Untrained\nMean", "Trained\nAttention", "Untrained\nAttention",
              "Uniform\nrandom", "Greedy\nrule"]
    lookup = {(r["kind"], r["group"], r["action_mode"]): r for r in groups}
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.7))
    for ax, metric in zip(axes, ("acs", "fairness")):
        upper = 0.
        for index, key in enumerate(keys):
            row = lookup[key]
            mean = row[metric + "_mean"]
            std = row[metric + "_std"]
            color = "#0072B2" if key[1] == "mean" else "#D55E00" if key[1] == "attention" else "#444444"
            marker = "o" if key[0] == "trained" else "D" if key[0] == "untrained" else "s"
            ax.errorbar(index, mean, yerr=std, fmt=marker, color=color, capsize=4,
                        markerfacecolor="white" if key[0] == "untrained" else color,
                        markersize=7, elinewidth=1.4)
            upper = max(upper, mean + (std or 0))
            ax.annotate(f"{mean:.3f}", (index, mean + (std or 0)), xytext=(0, 7),
                        textcoords="offset points", ha="center", fontsize=8)
        ax.set_xticks(range(len(labels)), labels, fontsize=9)
        ax.set(ylabel="ACS" if metric == "acs" else "Jain fairness", xlim=(-.6, 5.6),
               ylim=(0, max(.15, upper * 1.25)))
    fig.suptitle("Learning contribution on held-out start positions", fontsize=13)
    fig.text(.5, .05, "Trained: SD across training models. Untrained: SD across initializations. Uniform: SD across policy repeats. Greedy: SD across scenes.",
             ha="center", fontsize=7.8)
    fig.text(.5, .015, "Each model averages scenes and sampling repeats first. SD sources differ; error bars are descriptive, not significance tests.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .11, 1, .94))
    _save(fig, output, "random-controls-comparison", summary["smoke"])


def _paired(replicates, output, summary):
    rows = [r for r in replicates if r["kind"] == "trained"]
    values = {(r["group"], r["action_mode"], int(r["training_seed"])): r for r in rows}
    seeds = summary["training_seeds"]
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.7))
    for ax, metric in zip(axes, ("acs", "fairness")):
        upper = 0.
        for index, group in enumerate(GROUPS):
            for seed in seeds:
                ax.plot([index-.15, index+.15], [float(values[group, mode, seed][metric+"_mean"])
                        for mode in ("deterministic", "sampled")], color="#AAAAAA", linewidth=.9, zorder=1)
            for offset, mode, marker in ((-.15, "deterministic", "o"), (.15, "sampled", "s")):
                scores = np.array([float(values[group, mode, seed][metric+"_mean"]) for seed in seeds])
                std = float(scores.std(ddof=1)) if len(scores) > 1 else None
                ax.scatter(np.full(len(scores), index+offset), scores, marker=marker, s=25,
                           facecolors="white", edgecolors=COLORS[mode], zorder=2)
                ax.errorbar(index+offset, scores.mean(), yerr=std, color=COLORS[mode], fmt=marker,
                            capsize=4, markersize=7, zorder=3, label=mode.capitalize() if index == 0 else None)
                upper = max(upper, scores.mean()+(std or 0))
        ax.set_xticks(range(len(GROUPS)), [LABELS[g] for g in GROUPS], fontsize=9)
        ax.set(ylabel="ACS" if metric == "acs" else "Jain fairness", xlim=(-.5, 3.5),
               ylim=(0, max(.15, upper*1.2)))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, .92),
               ncol=2, fontsize=9)
    fig.suptitle("Execution strategies on the same frozen trained checkpoints", fontsize=13)
    fig.text(.5, .05, "Open markers are individual model means; gray lines pair the same checkpoint. Filled markers and bars show model mean ± sample SD.",
             ha="center", fontsize=8)
    fig.text(.5, .015, f"{len(summary['scene_seeds'])} held-out start-position seeds; {len(summary['policy_seeds'])} sampling repeats per model. No new training; map and network size fixed.",
             ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .11, 1, .86))
    _save(fig, output, "new-scene-paired-execution-comparison", summary["smoke"])


def plot_bundle(data_dir, output_dir, *, allow_smoke=False):
    data, output = Path(data_dir), Path(output_dir)
    if output.exists():
        raise FileExistsError(output)
    summary = json.loads((data / "summary.json").read_text(encoding="utf-8"))
    if summary.get("smoke") or not summary.get("eligible_for_report"):
        if not allow_smoke:
            raise ValueError("A smoke summary is ineligible for report figures.")
        if summary.get("eligible_for_report"):
            raise ValueError("Smoke eligibility is inconsistent.")
    elif summary.get("job_count") != 70 or summary.get("scene_episode_count") != 1400:
        raise ValueError("Formal figure inputs must contain the full 70-job, 1400-episode protocol.")
    groups = _rows(data / "group_scores.csv")
    expected = {(r["kind"], r["group"], r["action_mode"]): r for r in summary["groups"]}
    if len(groups) != len(expected):
        raise ValueError("Group CSV differs from the verified summary.")
    for row in groups:
        reference = expected[row["kind"], row["group"], row["action_mode"]]
        for metric in ("acs", "fairness"):
            for suffix in ("_mean", "_std"):
                value = row[metric+suffix]
                target = reference[metric+suffix]
                if not ((value == "" and target is None) or (value != "" and target is not None and
                        np.isclose(float(value), target, rtol=1e-12, atol=1e-12))):
                    raise ValueError("Group CSV scores differ from the verified summary.")
    replicates = _rows(data / "replicate_scores.csv")
    output.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
                         "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.alpha": .15, "legend.frameon": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    _controls(summary["groups"], output, summary)
    _paired(replicates, output, summary)
    provenance = {"eligible_for_report": summary["eligible_for_report"], "smoke": summary["smoke"],
                  "plot_source_sha256": digest(__file__), "numpy": np.__version__,
                  "matplotlib": matplotlib.__version__,
                  "data_sha256": {p.name: digest(p) for p in sorted(data.iterdir()) if p.is_file()},
                  "figure_sha256": {p.name: digest(p) for p in sorted(output.iterdir()) if p.is_file()}}
    with (output / "figure_provenance.json").open("x", encoding="utf-8") as handle:
        json.dump(provenance, handle, ensure_ascii=False, indent=2, allow_nan=False)
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--allow-smoke", action="store_true")
    args = parser.parse_args()
    result = plot_bundle(args.data_dir, args.output_dir, allow_smoke=args.allow_smoke)
    print(json.dumps({"eligible_for_report": result["eligible_for_report"], "output": args.output_dir}))


if __name__ == "__main__":
    main()
