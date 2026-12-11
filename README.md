# Before Attributing Gains to Attention: An Empirical Audit of Multi-UAV PPO Coverage

Official code, archived checkpoints, per-scene evaluation records, training logs, figure-generation scripts, LaTeX source (CVPR 2026 template), and ARIS workflow provenance for:

> **Before Attributing Gains to Attention: An Empirical Audit of Multi-UAV PPO Coverage**  
> Lv Liuyi — School of Artificial Intelligence, Beijing University of Posts and Telecommunications  
> Paper PDF: [`papers/research.pdf`](papers/research.pdf)

---

## Overview of Findings

We conduct a controlled empirical audit of a six-UAV persistent wireless coverage simulation trained from scratch with shared-parameter Proximal Policy Optimization (PPO, 100 episodes / 25,600 environment steps per model, three training seeds `42, 142, 242`):

- **Execution mode outweighs encoder choice at fixed weights (E1, 1,400 episodes):** Switching the exact same three frozen mean-pooling checkpoints from latent-mean (`tanh(mu)`) to sampled execution raises Average Coverage Score (ACS) from `0.0749 ± 0.0243` to `0.3100 ± 0.0225` (mean paired gain `+0.2351`), reversing the observed mean ordering between attention and mean pooling.
- **Action coordinates reshape the behavior prior (E2, 920 episodes + 10⁶-sample numerical diagnostic):** Replacing polar commands with Cartesian commands yields no consistent trained improvement (`0.2420 ± 0.0048` vs. `0.2116 ± 0.0483`; 2 seeds decrease, 1 increases).
- **Better untrained priors do not guarantee trained gains (E3, 1,340 episodes + 360 paired replay episodes):** Scaling the Cartesian actor head by `0.01` creates a strong untrained prior (`0.6153 ± 0.0007`), yet trained ACS changes only from `0.2147 ± 0.0492` to `0.2166 ± 0.0936` (1 of 3 seeds improves). On 20 matched starts (180 paired comparisons), all three small-head policies lose coverage relative to their own reconstructed initial weights (`0.6142 -> 0.2166`, mean paired delta `-0.3977 ± 0.0936`).
- **Training-trajectory dynamics (archived 100-episode rollout logs):** Small-head (high prior) and default (low prior) Cartesian runs move toward each other within 30 episodes and finish in the same `0.20–0.24` final-window mean ACS band (`0.2345` vs. `0.2016`), while small-head runs incur a large episode-1 critic value-loss spike (`63.22 ± 6.02` vs. `0.41 ± 0.51` for default Cartesian).
- **Communication deadlines vs. overlapping footprints (1,100 closed-loop episodes + 24 fixed trajectories / 120 offline conditions):** At a 15 ms deadline, `25.1%` (mean) and `30.9%` (attention) of geometrically eligible links fail, yet ACS stays within `0.001` of its 100 ms value because `98.7%` and `96.5%` of rejected links hit points still served by another UAV. At 4 ms, overlap buffering breaks down and ACS drops across every trained model.

---

## Repository Structure

```text
.
├── assets/models/          # 21 archived final checkpoints, configs, and 100-episode training.csv logs
├── baseline/               # Complete UAV simulator, PPO agent, extractors, physics models, and unit tests
├── data/                   # Raw per-scene evaluation CSVs for E1 (1,400), E2 (920), and E3 (1,340)
├── final_additions/
│   ├── communication/      # 1,100-episode deadline sweep + 24 fixed-trajectory NPZs & reproduction script
│   └── paired/             # 180-pair before/after training reconstruction & CPU replay protocol
├── papers/                 # CVPR 2026 LaTeX source (research.tex), references.bib, figures/, tables/, research.pdf
├── provenance/             # ARIS workflow records, citation audits, claim audits, and CVPR review logs
├── results/                # Independently recomputed aggregate CSVs, paired deltas, and training dynamics
├── src/                    # Independent statistical aggregation (analysis.py) & training_dynamics.py
├── tests/                  # Scientific regression test suite (test_analysis.py)
├── tools/                  # Vector figure & LaTeX table generator (make_figures.py)
└── .aris/runs/             # ARIS run-state tracking records
```

---

## Quickstart Reproduction

### 1. Reproduce All Tables (Tables 2–4, 6), Training Dynamics, and Figures (Figures 1–6) — No GPU Required

```bash
python -m pip install -r requirements-analysis.txt
python -m unittest discover -s tests -v
python -m src.analysis
python tools/make_figures.py
python final_additions/communication/reproduce.py
```

This verifies:
- 8 scientific regression tests (averaging hierarchy, seed pairing, action-adapter geometry, and training-dynamics bounds),
- zero-discrepancy (`< 1.3e-16`) re-aggregation of all 3,660 archived evaluation episodes (`results/groups.csv`, `results/replicates.csv`, `results/paired_deltas.csv`),
- the 1,000,000-sample / 128-node Gauss–Hermite action-distribution check (`results/action_distribution.csv`),
- 100-episode training-trajectory summaries across all archived models (`results/training_dynamics_*.csv`),
- all 6 vector PDF figures in `papers/figures/` and LaTeX tables in `papers/tables/`,
- all 1,100 closed-loop deadline episodes, 24 fixed trajectories, and 120 offline re-evaluations.

### 2. Replay Table 5 (Paired Before/After Training Evaluation) on CPU PyTorch

```bash
python -m pip install -r baseline/requirements.txt
python final_additions/paired/run_paired.py
```

See [`final_additions/paired/README.md`](final_additions/paired/README.md) for reconstruction tolerances and witness-tensor verification details.

### 3. Run Simulator Unit Tests or Evaluate a Frozen Checkpoint

```bash
cd baseline
python -m unittest discover -s tests -v
python -m scripts.evaluate \
  --config ../assets/models/cartesian_small_head-seed42/config.yaml \
  --checkpoint ../assets/models/cartesian_small_head-seed42/model.pt \
  --seeds 10050 --action-mode sampled --policy-seed 20009 \
  --device cpu --output-dir ../runs/small42-example
```

### 4. Compile the CVPR 2026 Paper

From `papers/`, compile with [Tectonic](https://tectonic-typesetting.github.io/) or standard `pdflatex` + `bibtex`:

```bash
cd papers
tectonic -X compile research.tex
```

---

## ARIS Research Workflow & Provenance

This project was constructed using [ARIS (Auto-Research-In-Sleep)](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep) (pinned revision `f76ec8d6b77792e2242cca049e08d0cbb7d54e19`). Complete audit trails are preserved in [`provenance/`](provenance/) and [`.aris/runs/`](.aris/runs/):

- `provenance/ARIS_WORKFLOW_RECORD.md` — ARIS skill stages, state tracking, and review routing
- `provenance/CITATION_AUDIT.md` — primary-source verification of cited works
- `provenance/FINAL_PAPER_CLAIM_AUDIT.md` — zero-context numerical claim verification for E1–E3
- `provenance/PAPER_REVIEW_ROUND1.md` & `PAPER_REVIEW_ROUND2.md` — iterative manuscript reviews
- `provenance/CROSS_MODEL_CVPR_REVIEW.md` — independent fresh-context CVPR review and resolution log for the final GitHub release
