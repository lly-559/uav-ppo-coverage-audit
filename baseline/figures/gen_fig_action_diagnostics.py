"""Plot frozen-checkpoint action diagnostics from exported CSV/JSON, without Torch."""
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

LABELS = {"mean": "Mean\n+ neighbors", "attention": "Attention\n+ neighbors",
          "mean_no_neighbors": "Mean\nneighbors\nhidden", "attention_no_neighbors": "Attention\nneighbors\nhidden"}
MODES = ("deterministic", "sampled")
COLORS = {"deterministic": "#0072B2", "sampled": "#D55E00"}


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(fig, output, name):
    fig.savefig(output / (name + ".pdf"), bbox_inches="tight")
    fig.savefig(output / (name + ".png"), bbox_inches="tight", dpi=300)
    plt.close(fig)


def paired_points(ax, names, values, training_seeds):
    for index, group in enumerate(names):
        for seed in training_seeds:
            ax.plot([index - .15, index + .15], [values[group, mode, seed] for mode in MODES],
                    color="#AAAAAA", linewidth=.8, alpha=.65, zorder=1)
        for offset, mode, marker in ((-.15, "deterministic", "o"), (.15, "sampled", "s")):
            scores = np.array([values[group, mode, seed] for seed in training_seeds])
            ax.scatter(np.full(len(scores), index + offset), scores, s=24, marker=marker,
                       facecolors="none", edgecolors=COLORS[mode], zorder=2)
            ax.errorbar(index + offset, scores.mean(), yerr=scores.std(ddof=1), fmt=marker,
                        color=COLORS[mode], capsize=4, markersize=6, zorder=3,
                        label=mode.capitalize() if index == 0 else None)
    ax.set_xticks(range(len(names)), [LABELS[name] for name in names], fontsize=8)
    ax.set_xlim(-.5, len(names) - .5)


def comparison(data, summary, output):
    rows = read_csv(data / "checkpoint_scores.csv")
    names = list(dict.fromkeys(row["group"] for row in rows))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3))
    for ax, metric in zip(axes, ("acs", "fairness")):
        values = {(r["group"], r["action_mode"], int(r["training_seed"])): float(r[metric + "_mean"]) for r in rows}
        paired_points(ax, names, values, summary["training_seeds"])
        ax.set_ylabel("ACS" if metric == "acs" else "Jain fairness")
        ax.set_ylim(0, .4 if metric == "acs" else .6)
    axes[0].legend(loc="upper left", fontsize=9)
    fig.suptitle("Same frozen checkpoints and evaluation scenes; no new training", fontsize=11)
    fig.text(.5, .018, "Filled markers: mean ± sample SD across 3 training seeds. Open markers: model means; lines pair the same model.", ha="center", fontsize=8)
    fig.text(.5, -.015, "Per model: 10 deterministic scenes; sampled mean over the same 10 scenes × 3 policy seeds.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .09, 1, .95))
    save(fig, output, "action_mode_comparison")


def behavior(data, summary, output):
    rows = read_csv(data / "trajectory_diagnostics.csv")
    names = list(dict.fromkeys(row["group"] for row in rows))
    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.5))
    metrics = (("boundary_fraction_of_uav_steps", "Time on map boundary", 1),
               ("stationary_fraction_of_uav_steps", "Steps with movement < 1 mm", 1),
               ("ever_successfully_served_pois", "PoI served at least once", summary["matched_configuration"]["env"]["grid_size"] ** 2))
    for ax, (metric, label, maximum) in zip(axes, metrics):
        values = {}
        for name in names:
            for mode in MODES:
                for seed in summary["training_seeds"]:
                    selected = [float(r[metric]) for r in rows if r["group"] == name and r["action_mode"] == mode and int(r["training_seed"]) == seed]
                    expected = len(summary["scene_seeds"]) * (len(summary["policy_seeds"]) if mode == "sampled" else 1)
                    if len(selected) != expected:
                        raise ValueError("Trajectory rows must match the declared nested protocol.")
                    values[name, mode, seed] = float(np.mean(selected))
        paired_points(ax, names, values, summary["training_seeds"])
        # SD bars are unbounded summaries, so do not crop bars at 100%.
        upper = maximum * 1.03
        for name in names:
            for mode in MODES:
                scores = [values[name, mode, seed] for seed in summary["training_seeds"]]
                upper = max(upper, (np.mean(scores) + np.std(scores, ddof=1)) * 1.06)
        ax.set(ylabel=label, ylim=(0, upper))
        if maximum == 1:
            ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.5, .94), ncol=2, fontsize=8)
    fig.suptitle("Measured trajectory behavior on matched scenes", fontsize=11)
    fig.text(.5, .01, "Model means and sample SD across 3 training seeds; sampled repeats averaged within each model. Descriptive, not causal evidence.", ha="center", fontsize=8)
    fig.tight_layout(rect=(0, .08, 1, .89))
    save(fig, output, "action_mode_behavior")


def trajectories(data, summary, output):
    cases = summary["cases"]
    names = list(dict.fromkeys(case["group"] for case in cases))
    by_identity = {(case["group"], case["action_mode"]): case for case in cases}
    fig, axes = plt.subplots(2, len(names), figsize=(12.6, 7.0), squeeze=False)
    uav_colors = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#56B4E9"]
    size = summary["matched_configuration"]["env"]["map_size"]
    for column, name in enumerate(names):
        for row, mode in enumerate(MODES):
            case = by_identity[name, mode]
            path = data / case["trajectory_file"]
            if digest(path) != case["trajectory_sha256"]:
                raise ValueError("Case trajectory checksum mismatch.")
            with np.load(path, allow_pickle=False) as trace:
                positions, poi, counts = trace["positions_m"], trace["poi_positions_m"], trace["coverage_count"]
            ax = axes[row, column]
            image = ax.scatter(poi[:, 0], poi[:, 1], c=counts[-1] / case["steps"], cmap="Greys", vmin=0, vmax=1, marker="s", s=42, edgecolors="#DDDDDD", linewidths=.3, zorder=1)
            for uav in range(positions.shape[1]):
                color = uav_colors[uav % len(uav_colors)]
                ax.plot(positions[:, uav, 0], positions[:, uav, 1], color=color, linewidth=.7, alpha=.7)
                ax.scatter(*positions[0, uav], color=color, marker="^", s=20, zorder=3)
                ax.scatter(*positions[-1, uav], color=color, marker="x", s=25, zorder=3)
            title = LABELS[name].replace("\n", " ") if row == 0 else f"Sampled; policy seed {case['policy_seed']}"
            ax.set_title(f"{title}\ntrain {case['training_seed']}; ACS {case['acs']:.3f}; boundary {case['boundary_fraction_of_uav_steps']:.0%}", fontsize=9)
            ax.set(xlim=(-20, size + 20), ylim=(-20, size + 20), aspect="equal")
            ax.set_xticks([0, size / 2, size])
            ax.set_yticks([0, size / 2, size])
            ax.tick_params(labelsize=8)
            ax.grid(False)
            if row == 1: ax.set_xlabel("x (m)", fontsize=9)
            if column == 0: ax.set_ylabel(f"{mode.capitalize()}\ny (m)", fontsize=9)
    fig.suptitle("Same scene 10000 and checkpoint within each column", fontsize=11)
    fig.subplots_adjust(left=.06, right=.92, top=.84, bottom=.13, wspace=.29, hspace=.4)
    color_ax = fig.add_axes([.945, .28, .013, .30])
    fig.colorbar(image, cax=color_ax, label="PoI service frequency")
    fig.text(.5, .05, "Descriptive selection: median sampled-ACS model, then median policy repeat. Triangles = starts; crosses = ends; colors = UAVs.", ha="center", fontsize=8)
    fig.text(.5, .018, "Both modes use 256 slots. Original primary deterministic results remain unchanged.", ha="center", fontsize=8)
    save(fig, output, "action_mode_trajectories")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--output-dir", required=True, help="Fresh directory for PNG/PDF figures.")
    args = parser.parse_args()
    data, output = Path(args.data_dir), Path(args.output_dir)
    summary = json.loads((data / "summary.json").read_text(encoding="utf-8"))
    output.mkdir(parents=True, exist_ok=False)
    plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 10,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .15,
        "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42})
    comparison(data, summary, output)
    behavior(data, summary, output)
    trajectories(data, summary, output)
    provenance = {"plot_source_sha256": digest(__file__), "numpy": np.__version__, "matplotlib": matplotlib.__version__,
        "data_sha256": {p.relative_to(data).as_posix(): digest(p) for p in data.rglob("*") if p.is_file()},
        "figure_sha256": {p.name: digest(p) for p in output.iterdir() if p.is_file()}}
    with (output / "figure_provenance.json").open("x", encoding="utf-8") as handle:
        json.dump(provenance, handle, indent=2)
    print(f"FIGURES_OK={output}")


if __name__ == "__main__":
    main()
