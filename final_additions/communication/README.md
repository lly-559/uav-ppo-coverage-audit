# Communication deadline experiment

From the code package root, run the following command with Python and NumPy.

```shell
python final_additions/communication/reproduce.py
```

The program checks the five rows in the included manuscript section and regenerates the summaries under `derived/`. Pass `--output DIRECTORY` to choose a different output directory. The output includes per-group means, sample standard deviations, replicate counts, and the exact values behind the percentages in the text. This calculation reads the recorded episodes and trajectories. It takes no training steps.

## Data and units

| Input | Unit and use |
| --- | --- |
| `raw/closed/scores.csv` | One row per closed-loop simulation episode. There are 220 episodes per deadline and five deadlines, for 1,100 episodes. Each episode runs 256 slots with six UAVs and 100 fixed points. |
| `raw/closed/protocol.json` and `pilot.json` | Start, training and action-seed sets, environment and threshold calibration. The pilot used 20 historical random-policy starts (10010 through 10029). The formal experiment used new starts (11000 through 11009) on the same map. |
| `raw/fixed/trajectories/*.npz` | Twenty-four recorded 100 ms paths. Three starts and one stochastic action stream were selected from the formal experiment. Each of the six learned models contributes three paths. The random and greedy policies each contribute three paths. |
| `raw/fixed/fixed_vs_closed.csv` | One offline comparison per path and deadline, for 120 rows. Each row points to its source NPZ and matches one of the 1,100 closed-loop episodes by controller, replicate, action-stream label, scene and deadline. |
| `raw/*/summary.csv` and `status.json` | Archived aggregate outputs and counts. The script checks the independently reconstructed means and standard deviations against the archived values. |

The closed-loop rollout reuses the same action stream and start at each deadline, but its later actions can respond to the changed service history. Within each learned model, the estimate first averages the ten starts and three action streams. The dispersion describes the three model means. For uniform random the replicate is an action stream. For greedy it is a start.

In the fixed-path analysis each baseline-successful link passes the new deadline only if its recorded delay is strictly below the deadline. A rejected link is counted as covered by another UAV when at least one link to that point succeeds in the same slot. The fraction of lost point–time slots uses the count of previously served slots as its denominator. These ratios are computed per trajectory. Learned settings give equal weight to each seed after averaging its starts. For random and greedy, dispersion describes the three starts. A zero denominator gives an undefined ratio. The subset's 120 conditions reuse the same 24 paths.

## Simulation source

The two original simulation programs in `runners/` preserve the archived evaluation code. `uav_communication_threshold.py` runs the closed-loop threshold sweep. `uav_fixed_trajectory_redundancy.py` generates the baseline NPZ files, applies all five thresholds, and pairs the results with the closed-loop records. They retain historical server paths, including a path-containment guard. To port these programs, map the original baseline code to the package's `baseline/` directory and map the six frozen checkpoints to `assets/models/{mean,attention}-seed{42,142,242}/model.pt`. The first runner also uses historical trajectories for its pilot, whose calibration statistics and filenames are included here. The published grid is 1, 4, 15, 30 and 100 ms.

The input CSVs and NPZ arrays are copied from the completed 2026-11-18 runs. Absolute machine paths were removed from the packaged protocol JSONs, and pilot trajectory paths were shortened to filenames. The package retains every quantity used in the manuscript table and fixed-path reanalysis.
