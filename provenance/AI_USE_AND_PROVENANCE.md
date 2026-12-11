# Author–AI Division of Labor and Experimental Provenance

## 1. Author's Core Role (Lv Liuyi)

Throughout this project, the author led the scientific exploration, experimental analysis, and research direction:

- **Problem Formulation & Research Direction:** Defined the multi-UAV communication-coverage empirical audit on top of the author's ongoing multi-UAV PPO project, framing the central diagnostic questions rather than chasing unverified headline gains.
- **Iterative Exploration & Diagnostic Design:** Directed the progression across archived physics-based PPO experiments (E1–E3), identified the need to separate execution modes, coordinate adapters, and initialization priors, and initiated the follow-up wireless deadline sweep, fixed-trajectory overlap decomposition, paired initial-state replay, and 100-episode training-trajectory diagnostics.
- **Analytical Judgment & Scope Discipline:** Evaluated negative results and nonlearning controls (untrained, uniform physical, greedy), enforced conservative statistical boundaries (three training seeds, four distinct seed roles, no causal overclaiming), verified open-source release permissions for all code including `baseline/`, and published the public GitHub repository (`https://github.com/lly-559/uav-ppo-coverage-audit`).
- **Academic Responsibility:** Reviewed the final manuscript, figures, tables, and repository contents, and retains full responsibility for the scientific integrity of the submission.

## 2. ARIS Framework & AI Assistant Supporting Role

The project adopted the [ARIS (Auto-Research-In-Sleep)](https://github.com/wanshuiyin/Auto-claude-code-research-in-sleep) workflow (pinned revision `f76ec8d6b77792e2242cca049e08d0cbb7d54e19`) alongside AI coding assistants strictly in an execution, verification, and editorial support role:

- **Workflow Orchestration & Auditing:** Tracked research stages and review routing via ARIS `run_state.py` and `reviewer_route.py` (`.aris/runs/uav-final-20261129.json`, `.aris/runs/uav-final-20261211.json`). Earlier Codex-mirror runs executed literature retrieval, citation verification (`CITATION_AUDIT.md`), E1–E3 numerical claim checks (`FINAL_PAPER_CLAIM_AUDIT.md`), and two same-family manuscript reviews (`PAPER_REVIEW_ROUND1.md`, `PAPER_REVIEW_ROUND2.md`).
- **Scripted Re-aggregation & Visualization:** Assisted in implementing deterministic Python scripts for CSV aggregation (`src/analysis.py`), 1,000,000-sample action-distribution quadrature, archived training-curve aggregation (`src/training_dynamics.py`), unit tests (`tests/test_analysis.py`), and vector plotting (`tools/make_figures.py`).
- **Cross-Model Review & CVPR Polishing (2026-12-11):** An independent fresh-context AI review pass (`CROSS_MODEL_CVPR_REVIEW.md`) audited 147 scalar claims and all E1–E3 table cells, upgraded `papers/references.bib` to 27 verified formal publication records, replaced the embedded ZIP with the public GitHub link, and resolved layout and phrasing issues under the CVPR 2026 template.

## 3. Experimental Provenance Summary

- **E1–E3 Archived Server Runs (`data/E1`–`E3`, `assets/models/`):** 21 historical CPU training runs (seeds `42, 142, 242`; 100 episodes × 256 steps each) and 3,660 per-scene evaluation episodes; synthetic QA fixtures are strictly excluded.
- **Numerical Action-Adapter Check (`results/action_distribution.csv`):** Controlled distribution-only diagnostic (1,000,000 common Gaussian samples per std, 128-node Gauss–Hermite quadrature, RNG seed `20261105`).
- **Paired Before/After Replay (`final_additions/paired/`):** 180 matched initial-vs-final comparisons (360 CPU PyTorch 2.7.1 evaluations) verifying all 29 state tensors against an archived untrained witness checkpoint.
- **Communication Deadlines & Fixed Trajectories (`final_additions/communication/`):** 1,100 closed-loop episodes across five packet deadlines (`1–100 ms`) plus 24 fixed-trajectory replays (`120` offline link re-evaluations).
- **Training-Trajectory Diagnostics (`results/training_dynamics_*.csv`):** Recomputed directly from archived `assets/models/*/training.csv` logs with zero additional training.

*Automated AI reviews provide structured pre-submission auditing and do not replace official course AI or TA evaluation.*
