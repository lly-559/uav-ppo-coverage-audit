"""Recompute course-paper statistics from per-scene records (NumPy only)."""
from __future__ import annotations
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np

AXES = {'trained':'training_seed', 'untrained':'initialization_seed',
        'uniform_random':'policy_seed', 'greedy':'scene_seed'}
METRICS = ('acs','fairness','boundary_fraction_of_uav_steps',
           'mean_pair_distance_m','heading_resultant','mean_instantaneous_alignment',
           'mean_energy_used_j_per_uav','failed_fraction_of_physical_links')


def read_csv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def aggregate(rows, *, return_replicates=False):
    """Average repeats within scenes, scenes within models, then models equally.

    Model, initialization, random-policy and scene variation remain distinct.
    A scene is never promoted to an independent trained model.
    """
    groups = defaultdict(list)
    for r in rows:
        if r['kind'] not in AXES:
            raise ValueError(f"Unknown kind: {r['kind']}")
        groups[(r['kind'],r['group'],r['action_mode'])].append(r)
    output, replicate_rows = [], []
    for (kind,group,mode), records in sorted(groups.items()):
        axis = AXES[kind]
        by_rep = defaultdict(list)
        for r in records:
            if r.get(axis,'') == '':
                raise ValueError(f'Missing independent replicate {axis}')
            by_rep[int(r[axis])].append(r)
        reps=[]
        metrics=[m for m in METRICS if all(r.get(m,'')!='' for r in records)]
        for seed,rr in sorted(by_rep.items()):
            rep=dict(kind=kind,group=group,action_mode=mode,replicate_axis=axis,seed=seed)
            for metric in metrics:
                scenes=defaultdict(list)
                for r in rr:
                    value=float(r[metric])
                    if not np.isfinite(value):
                        raise ValueError(f'Non-finite {metric}')
                    scenes[int(r['scene_seed'])].append(value)
                rep[metric]=float(np.mean([np.mean(v) for v in scenes.values()]))
            reps.append(rep)
            replicate_rows.append(rep)
        out=dict(kind=kind,group=group,action_mode=mode,replicate_axis=axis,
                 replicate_count=len(reps),scene_episode_count=len(records))
        for metric in metrics:
            values=np.array([r[metric] for r in reps])
            out[metric+'_mean']=float(values.mean())
            out[metric+'_std']=float(values.std(ddof=1)) if len(values)>1 else None
        output.append(out)
    return (output,replicate_rows) if return_replicates else output


def paired_deltas(before, after):
    def index(rows):
        d={int(r['seed']):float(r['value']) for r in rows}
        if len(d)!=len(rows):
            raise ValueError('Duplicate pairing identity')
        return d
    a,b=index(before),index(after)
    if set(a)!=set(b):
        raise ValueError('Pairing requires identical independent seeds')
    return [(seed,b[seed]-a[seed]) for seed in sorted(a)]


def physical_velocity(commands,max_speed,mode):
    """Float64 analysis implementation; runtime adapter is in baseline/policies."""
    a=np.asarray(commands,dtype=float)
    if a.ndim!=2 or a.shape[1]!=2 or not np.isfinite(a).all() or np.any(abs(a)>1):
        raise ValueError('Expected finite bounded (N,2) commands')
    if not np.isfinite(max_speed) or max_speed<=0:
        raise ValueError('Positive finite speed required')
    if mode=='cartesian':
        return max_speed*a/np.maximum(1.,np.linalg.norm(a,axis=1,keepdims=True))
    if mode=='polar':
        speed=(a[:,0]+1.)*.5*max_speed
        angle=np.pi*a[:,1]
        return speed[:,None]*np.column_stack((np.cos(angle),np.sin(angle)))
    raise ValueError('Unknown mode')


def gaussian_heading_moment(mean,std,nodes=128):
    if std<0 or not np.isfinite([mean,std]).all():
        raise ValueError('Finite Gaussian parameters required')
    x,w=np.polynomial.hermite.hermgauss(nodes)
    theta=np.pi*np.tanh(mean+np.sqrt(2)*std*x)
    return float(w@np.cos(theta)/np.sqrt(np.pi)),float(w@np.sin(theta)/np.sqrt(np.pi))


def write_csv(path,rows):
    keys=list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('w',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys)
        writer.writeheader();writer.writerows(rows)


def run(root):
    root=Path(root)
    out=root/'results';out.mkdir(exist_ok=True)
    all_groups,all_reps=[],[]
    verification=[]
    for batch in ('E1','E2','E3'):
        records=read_csv(root/'data'/batch/'evaluation_scenes.csv')
        identities=[(r['job_id'],r['scene_seed']) for r in records]
        if len(identities)!=len(set(identities)):
            raise ValueError(f'Duplicate scene records in {batch}')
        groups,reps=aggregate(records,return_replicates=True)
        reference=read_csv(root/'data'/batch/'original_group_scores.csv')
        lookup={(r['kind'],r['group'],r['action_mode']):r for r in reference}
        max_error=0.
        for row in groups:
            ref=lookup[(row['kind'],row['group'],row['action_mode'])]
            if row['replicate_count']!=int(ref['replicate_count']):
                raise ValueError(f'Wrong independent count in {batch}')
            for metric in ('acs','fairness'):
                for suffix in ('mean','std'):
                    key=metric+'_'+suffix
                    error=abs(row[key]-float(ref[key]));max_error=max(max_error,error)
                    if error>1e-12:
                        raise ValueError(f'Aggregation mismatch: {batch} {key} {error}')
        all_groups.extend([dict(batch=batch,**r) for r in groups])
        all_reps.extend([dict(batch=batch,**r) for r in reps])
        verification.append(dict(batch=batch,episodes=len(records),groups=len(groups),
                                 max_aggregation_absolute_error=max_error))
    write_csv(out/'groups.csv',all_groups)
    write_csv(out/'replicates.csv',all_reps)
    deltas=[]
    contrasts=[('E1','mean','deterministic','mean','sampled','execution_mean'),
               ('E1','attention','deterministic','attention','sampled','execution_attention'),
               ('E1','mean','sampled','attention','sampled','attention_minus_mean'),
               ('E2','polar','sampled','cartesian','sampled','cartesian_minus_polar'),
               ('E3','cartesian','sampled','cartesian_small_head','sampled','small_minus_default')]
    for batch,g0,m0,g1,m1,name in contrasts:
        for metric in ('acs','fairness'):
            def select(group,mode):
                return [dict(seed=r['seed'],value=r[metric]) for r in all_reps
                        if r['batch']==batch and r['kind']=='trained'
                        and r['group']==group and r['action_mode']==mode]
            pairs=paired_deltas(select(g0,m0),select(g1,m1))
            for seed,delta in pairs:
                deltas.append(dict(batch=batch,contrast=name,metric=metric,seed=seed,delta=delta))
    write_csv(out/'paired_deltas.csv',deltas)
    # Controlled diagnostic, independent of any training or saved policy.
    rng=np.random.default_rng(20261105)
    eps=rng.standard_normal((1_000_000,2))
    distributions=[]
    for std in (.2,.4,.6,.8,1.):
        c,s=gaussian_heading_moment(0.,std)
        a=np.tanh(std*eps)
        for mode in ('polar','cartesian'):
            v=physical_velocity(a,25.,mode)
            speed=np.linalg.norm(v,axis=1)
            angle=np.arctan2(v[:,1],v[:,0])
            distributions.append(dict(std=std,mode=mode,samples=len(eps),rng_seed=20261105,
                mean_speed=float(speed.mean()),mean_velocity_x=float(v[:,0].mean()),
                mean_velocity_y=float(v[:,1].mean()),heading_resultant=float(abs(np.exp(1j*angle).mean())),
                polar_cos_quadrature=c if mode=='polar' else '',
                polar_sin_quadrature=s if mode=='polar' else ''))
    write_csv(out/'action_distribution.csv',distributions)
    from src.training_dynamics import summarize_training_dynamics
    summarize_training_dynamics(root)
    checks=dict(status='PASS',source='archived server scene records and training logs; recomputed locally',
                batches=verification,total_scene_episodes=sum(r['episodes'] for r in verification),
                training_rerun_this_session=False,numerical_distribution_samples_per_cell=1_000_000,
                quadrature_nodes=128)
    (out/'verification.json').write_text(json.dumps(checks,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(checks,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',default=str(Path(__file__).resolve().parents[1]))
    run(p.parse_args().root)
