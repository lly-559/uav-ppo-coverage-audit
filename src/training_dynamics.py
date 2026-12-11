"""Reproducible training-trajectory diagnostics from archived model CSVs."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from src.analysis import read_csv, write_csv

TRAINING_GROUPS = (
    'mean',
    'attention',
    'cartesian',
    'cartesian_small_head',
)
TRAINING_SEEDS = (42, 142, 242)


def summarize_training_dynamics(root: Path):
    """Aggregate 100-episode training curves across the three training seeds."""
    root = Path(root)
    models_dir = root / 'assets' / 'models'
    curve_rows = []
    seed_summary_rows = []
    group_summary_rows = []

    # Verify polar and attention share identical deterministic training metrics.
    for seed in TRAINING_SEEDS:
        attn_rows = read_csv(models_dir / f'attention-seed{seed}' / 'training.csv')
        polar_rows = read_csv(models_dir / f'polar-seed{seed}' / 'training.csv')
        if len(attn_rows) != len(polar_rows):
            raise ValueError(f'Length mismatch between attention and polar seed {seed}')
        for a, p in zip(attn_rows, polar_rows):
            for col in ('episode', 'acs', 'fairness', 'reward_sum', 'value_loss'):
                if abs(float(a[col]) - float(p[col])) > 1e-12:
                    raise ValueError(f'Metric mismatch {col} for polar vs attention seed {seed}')

    for group in TRAINING_GROUPS:
        by_ep_acs = {ep: [] for ep in range(1, 101)}
        by_ep_fair = {ep: [] for ep in range(1, 101)}
        by_ep_rew = {ep: [] for ep in range(1, 101)}
        by_ep_vloss = {ep: [] for ep in range(1, 101)}
        seed_records = []

        for seed in TRAINING_SEEDS:
            rows = read_csv(models_dir / f'{group}-seed{seed}' / 'training.csv')
            if len(rows) != 100:
                raise ValueError(f'Expected 100 episodes for {group}-seed{seed}, got {len(rows)}')
            episodes = [int(r['episode']) for r in rows]
            if episodes != list(range(1, 101)):
                raise ValueError(f'Non-contiguous episodes in {group}-seed{seed}')
            acs = np.array([float(r['acs']) for r in rows], dtype=float)
            fair = np.array([float(r['fairness']) for r in rows], dtype=float)
            rew = np.array([float(r['reward_sum']) for r in rows], dtype=float)
            vloss = np.array([float(r['value_loss']) for r in rows], dtype=float)
            if not (np.isfinite(acs).all() and np.isfinite(fair).all()
                    and np.isfinite(rew).all() and np.isfinite(vloss).all()):
                raise ValueError(f'Non-finite training value in {group}-seed{seed}')

            for idx, ep in enumerate(episodes):
                by_ep_acs[ep].append(float(acs[idx]))
                by_ep_fair[ep].append(float(fair[idx]))
                by_ep_rew[ep].append(float(rew[idx]))
                by_ep_vloss[ep].append(float(vloss[idx]))

            rec = dict(
                group=group,
                seed=seed,
                ep1_acs=float(acs[0]),
                ep1_10_acs=float(acs[:10].mean()),
                ep21_30_acs=float(acs[20:30].mean()),
                ep91_100_acs=float(acs[90:100].mean()),
                delta_last_minus_first10_acs=float(acs[90:100].mean() - acs[:10].mean()),
                ep1_fairness=float(fair[0]),
                ep1_10_fairness=float(fair[:10].mean()),
                ep91_100_fairness=float(fair[90:100].mean()),
                ep1_reward=float(rew[0]),
                ep1_10_reward=float(rew[:10].mean()),
                ep91_100_reward=float(rew[90:100].mean()),
                ep1_value_loss=float(vloss[0]),
                ep1_10_value_loss=float(vloss[:10].mean()),
                ep91_100_value_loss=float(vloss[90:100].mean()),
            )
            seed_records.append(rec)
            seed_summary_rows.append(rec)

        for ep in range(1, 101):
            a_vals = np.array(by_ep_acs[ep])
            f_vals = np.array(by_ep_fair[ep])
            r_vals = np.array(by_ep_rew[ep])
            v_vals = np.array(by_ep_vloss[ep])
            curve_rows.append(dict(
                group=group,
                episode=ep,
                acs_mean=float(a_vals.mean()),
                acs_std=float(a_vals.std(ddof=1)),
                acs_min=float(a_vals.min()),
                acs_max=float(a_vals.max()),
                fairness_mean=float(f_vals.mean()),
                reward_mean=float(r_vals.mean()),
                value_loss_mean=float(v_vals.mean()),
                value_loss_std=float(v_vals.std(ddof=1)),
                value_loss_min=float(v_vals.min()),
                value_loss_max=float(v_vals.max()),
            ))

        gs = dict(group=group, replicate_count=len(seed_records))
        for key in (
            'ep1_acs', 'ep1_10_acs', 'ep21_30_acs', 'ep91_100_acs',
            'delta_last_minus_first10_acs', 'ep1_reward', 'ep1_10_reward',
            'ep91_100_reward', 'ep1_value_loss', 'ep1_10_value_loss',
            'ep91_100_value_loss',
        ):
            vals = np.array([r[key] for r in seed_records], dtype=float)
            gs[key + '_mean'] = float(vals.mean())
            gs[key + '_std'] = float(vals.std(ddof=1))
        group_summary_rows.append(gs)

    out = root / 'results'
    out.mkdir(exist_ok=True)
    write_csv(out / 'training_dynamics_curves.csv', curve_rows)
    write_csv(out / 'training_dynamics_seeds.csv', seed_summary_rows)
    write_csv(out / 'training_dynamics_summary.csv', group_summary_rows)
    return curve_rows, seed_summary_rows, group_summary_rows


if __name__ == '__main__':
    summarize_training_dynamics(Path(__file__).resolve().parents[1])
    print('Wrote training dynamics summaries to results/')
