"""Plot exported physical-experiment CSV/JSON; no Torch or weights are needed."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LABELS = {"mean": "Mean + neighbors", "attention": "Attention + neighbors",
          "mean_no_neighbors": "Mean, neighbors hidden", "attention_no_neighbors": "Attention, neighbors hidden", "greedy": "Greedy rule"}
COLORS = {"mean": "#0072B2", "attention": "#D55E00", "mean_no_neighbors": "#56B4E9", "attention_no_neighbors": "#CC79A7", "greedy": "#333333"}


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def save(fig, output, name):
    fig.savefig(output / (name + ".pdf"), bbox_inches="tight")
    fig.savefig(output / (name + ".png"), dpi=300, bbox_inches="tight")
    plt.close(fig)


def training_curves(data, summary, output):
    rows = read_csv(data / "training_curves.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.0))
    for group in summary["groups"]:
        name = group["group"]
        if group["training_seed_count"] is None:
            continue
        runs = [[row for row in rows if row["group"] == name and int(row["training_seed"]) == seed] for seed in summary["training_seeds"]]
        expected = [int(row["episode"]) for row in runs[0]]
        if not expected or any([int(row["episode"]) for row in run] != expected for run in runs):
            raise ValueError("Training episodes must align across seeds.")
        for ax, metric in zip(axes, ("acs", "fairness")):
            scores = np.array([[float(row[metric]) for row in run] for run in runs])
            mean, std = scores.mean(axis=0), scores.std(axis=0, ddof=1)
            style = "--" if "no_neighbors" in name else "-"
            ax.plot(expected, mean, color=COLORS[name], linestyle=style, label=LABELS[name])
            ax.fill_between(expected, mean - std, mean + std, color=COLORS[name], alpha=0.10)
    for ax, title in zip(axes, ("Training ACS", "Training Jain fairness")):
        ax.set(xlabel="Episode", ylabel=title, xlim=(1, len(expected)), ylim=(0, None))
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.04), ncol=2, fontsize=9)
    fig.text(0.5, -0.015, "Sampled training actions; curves: mean ± sample SD across 3 training seeds; no smoothing.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.03, 1, 0.90))
    save(fig, output, "training_curves")


def comparison(data, summary, output):
    checkpoints = read_csv(data / "checkpoint_scores.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    names = [group["group"] for group in summary["groups"]]
    labels = ["Mean\n+ neighbors", "Attention\n+ neighbors", "Mean\nneighbors\nhidden", "Attention\nneighbors\nhidden", "Greedy\nrule"]
    for index, group in enumerate(summary["groups"]):
        name = group["group"]
        for ax, metric in zip(axes, ("acs", "fairness")):
            mean = group[metric + "_mean"]
            std = group[metric + "_std_across_training_seeds"]
            if std is None:
                ax.scatter(index, mean, marker="D", s=65, color=COLORS[name], zorder=4)
            else:
                ax.errorbar(index, mean, yerr=std, fmt="o", color=COLORS[name], capsize=5, markersize=6, zorder=4)
                values = [float(row[metric + "_mean"]) for row in checkpoints if row["group"] == name]
                ax.scatter(index + np.linspace(-0.12, 0.12, len(values)), values, s=25, facecolors="none", edgecolors=COLORS[name], zorder=3)
            ax.annotate(f"{mean:.3f}", (index, mean + (std or 0)), xytext=(0, 8), textcoords="offset points", ha="center", fontsize=8)
    for ax, metric in zip(axes, ("ACS", "Jain fairness")):
        ax.set_xticks(range(len(names)), labels, fontsize=8)
        ax.set(ylabel=metric, xlim=(-0.5, len(names) - 0.5), ylim=(0, 0.30 if metric == "ACS" else 1.07))
    fig.suptitle("Final checkpoints: deterministic evaluation on the same 10 scenes", fontsize=11)
    fig.text(0.5, 0.01, "PPO: model means and SD across 3 training seeds. Greedy: scene mean only; no training SD.", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.06, 1, 0.96))
    save(fig, output, "evaluation_comparison")


def trajectories(data, summary, output):
    cases = summary["cases"]
    fig, axes = plt.subplots(2, len(cases), figsize=(14.0, 6.4))
    uav_colors = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9"]
    map_size = summary["matched_configuration"]["env"]["map_size"]
    for column, case in enumerate(cases):
        path = data / case["trajectory_file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != case["trajectory_sha256"]:
            raise ValueError("Representative trajectory checksum mismatch.")
        with np.load(path, allow_pickle=False) as archive:
            positions, poi, counts = archive["positions_m"], archive["poi_positions_m"], archive["coverage_count"]
        top, bottom = axes[:, column]
        top.scatter(poi[:, 0], poi[:, 1], s=5, color="#D5D5D5", zorder=1)
        for uav in range(positions.shape[1]):
            color = uav_colors[uav % len(uav_colors)]
            top.plot(positions[:, uav, 0], positions[:, uav, 1], color=color, linewidth=1.0, alpha=0.8)
            top.scatter(*positions[0, uav], color=color, marker="^", s=24, zorder=3)
            top.scatter(*positions[-1, uav], color=color, marker="x", s=30, zorder=4)
        seed_label = "rule" if case["training_seed"] is None else f"train seed {case['training_seed']}"
        title = LABELS[case["group"]].replace(" + ", "\n+ ").replace(", ", "\n")
        top.set_title(f"{title}\n{seed_label}; ACS {case['acs']:.3f}", fontsize=9)
        image = bottom.scatter(poi[:, 0], poi[:, 1], c=counts[-1] / case["steps"], s=130, marker="s", cmap="viridis", vmin=0, vmax=1)
        bottom.set_title(f"Ever served {case['ever_successfully_served_pois']}/100 PoI\nBoundary time {case['boundary_fraction_of_uav_steps']:.0%}", fontsize=9)
        for ax in (top, bottom):
            ax.set(xlim=(-20, map_size + 20), ylim=(-20, map_size + 20), aspect="equal")
            ax.set_xticks([0, map_size / 2, map_size])
            ax.set_yticks([0, map_size / 2, map_size])
            ax.grid(False)
            ax.tick_params(labelsize=7)
        bottom.set_xlabel("x (m)", fontsize=8)
        if column == 0:
            top.set_ylabel("Trajectory y (m)", fontsize=8)
            bottom.set_ylabel("PoI y (m)", fontsize=8)
    fig.suptitle("Same evaluation scene 10000: median-ACS checkpoint per learned group", fontsize=11)
    fig.subplots_adjust(left=0.045, right=0.93, bottom=0.10, top=0.83, wspace=0.30, hspace=0.45)
    color_ax = fig.add_axes([0.95, 0.17, 0.012, 0.25])
    fig.colorbar(image, cax=color_ax, label="PoI service frequency")
    fig.text(0.5, 0.025, "Top: one color per UAV; triangles = starts, crosses = ends. Bottom: successful-service fraction over 256 slots.", ha="center", fontsize=9)
    save(fig, output, "representative_trajectories")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", required=True, help="New directory for PDF/PNG figures.")
    args = parser.parse_args()
    data, output = Path(args.data_dir), Path(args.output_dir)
    summary = json.loads((data / "summary.json").read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.alpha": 0.15, "lines.linewidth": 1.8, "legend.frameon": False,
                         "pdf.fonttype": 42, "ps.fonttype": 42})
    training_curves(data, summary, output)
    comparison(data, summary, output)
    trajectories(data, summary, output)
    provenance = {"plot_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  "numpy": np.__version__, "matplotlib": matplotlib.__version__,
                  "data_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in data.iterdir() if p.is_file()},
                  "figure_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in output.iterdir() if p.is_file()}}
    with (output / "figure_provenance.json").open("x", encoding="utf-8") as handle:
        json.dump(provenance, handle, indent=2)
    print(f"FIGURES_OK={output}")


if __name__ == "__main__":
    main()
