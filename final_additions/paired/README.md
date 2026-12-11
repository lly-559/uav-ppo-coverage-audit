# Matched pre-training and post-training evaluation

This supplement measures how coverage and Jain fairness change after 100 training episodes for the three archived Cartesian small-head PPO models. Both stages run in the same local software environment. Each pair uses the same training seed, reset scene and action-sampling seed. Each trajectory evolves in closed loop.

## Reproduce

Unpack the companion archive. From its root, run the following in a Python environment with PyTorch, NumPy, Gymnasium and PyYAML.

```sh
python final_additions/paired/run_paired.py --out paired-rerun
```

The script reads `baseline/`, `data/E3/` and the three `assets/models/cartesian_small_head-seed*/` directories. Use `--models PATH` to select a separate model directory. Three workers run independently with one PyTorch thread each. Set `--workers 1` for sequential execution. Choose a fresh output directory for each run. The packaged measurements and software versions are under `results/`.

## Inputs and checks

The training job saved the final weights for seeds 42, 142 and 242. The script reconstructs their zero-update weights by executing the archived initialization sequence, including actor weight and bias scaling by 0.01. It checks the same constructor against every state tensor of the archived zero-update model initialized with seed 342. For each actual training seed, it also replays the first pre-update training trajectory and compares its coverage, fairness and total reward to the server log. The seed 342 model only validates reconstruction and contributes no performance samples.

The predeclared primary subset contains the first three E3 scenes. A coverage check on all 20 E3 scenes includes those same three scenes. Each scope uses all three policy-sampling seeds and all three training seeds. The full run produces 180 matched pairs, 360 evaluation episodes and three additional first-episode replays. There are zero new PPO updates.

## Measurements

| Scope | Metric | Zero-update mean | Final mean | Paired change, mean ± sample SD |
| --- | --- | ---: | ---: | ---: |
| First three scenes | ACS | 0.6122 | 0.2223 | −0.3899 ± 0.0962 |
| First three scenes | Jain fairness | 0.9217 | 0.3301 | −0.5916 ± 0.1541 |
| All 20 scenes | ACS | 0.6142 | 0.2166 | −0.3977 ± 0.0936 |
| All 20 scenes | Jain fairness | 0.9156 | 0.3184 | −0.5972 ± 0.1455 |

Both metrics declined for each of the three models under this fixed budget. The 29 initialization witness tensors matched exactly. The first-episode ACS, fairness and total reward matched the training log for each model. Across the 180 final-policy replays, the largest discrepancy against the archived ACS was 1.44 × 10⁻⁸, and every fairness score matched exactly. The local CPU run used Python 3.10.18 and PyTorch 2.7.1+cu126.

## Read the results

- `pairs.csv` contains one row per training seed, scene and policy seed. Values prefixed `zero_` and `final_` are locally evaluated. The `archived_final_` columns are the original server observations. Both endpoints of each reported difference use local measurements.
- `replicates.csv` averages matched differences over scenes and policy seeds within each trained model. `summary.csv` reports means and sample standard deviations across those three model-level values.
- `audit.json` contains checkpoint checksums, the initialization witness comparison, first-episode replay checks and the observed discrepancies against archived final results. Differences across library versions or CPU implementations can affect closed-loop trajectories.
