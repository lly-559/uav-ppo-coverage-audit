# Paper plan

## Survey

Title: Communication-Constrained Multi-UAV Coverage with Reinforcement Learning: Models, Representations, and Reproducible Evaluation.

Sections: scope and search protocol; system and communication models; optimization and learning families; attention and communication; action interfaces and initialization; evidence-based evaluation; open problems; conclusion.

Differentiator: a narrow cross-layer taxonomy connecting physical service, executable control, representation, and statistical unit. Existing general UAV/MARL surveys must be credited; no claim to be the first survey.

Artifacts: verified bibliography and search log; comparison table with source-supported descriptions; taxonomy table; practical experimental protocol. Illustrations are explanatory, not measured evidence.

## Empirical paper

Title: Before Attributing Gains to Attention: An Empirical Audit of Multi-UAV PPO Coverage.

Questions: (1) frozen mean vs sampled execution, (2) attention vs mean pooling and neighbor ablations, (3) polar vs Cartesian commands, (4) small-head Cartesian initialization and independent untrained controls.

Evidence batches: E1 scenes 10010--10029; E2 scenes 10030--10049; E3 scenes 10050--10069. Historical pilot scenes 10000--10009 remain context only. E1/E2/E3 share some trained checkpoints, so do not count them as independent training replications.

Tables: environment and model differences; execution/representation comparison; E2 action comparison; E3 initialization comparison and untrained/random/greedy controls. Figures: architecture vs execution interaction; boundary occupancy vs ACS; E3 seedwise paired differences; controlled action-distribution numerical experiment.

Statistics: average scene and sampling repeats inside independent models; sample SD over three training/initialization seeds. Uniform controls use three policy seeds; greedy variability is over scenes. No significance or causal claims from three seeds or pooled episodes.

Main contribution is a reproducible diagnostic protocol and a controlled failure case, not an architectural improvement claim. Preserve failed intervention and protocol limitations.
