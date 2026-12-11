"""Map two bounded policy commands to physical speed/heading in SI units.

PPO likelihoods remain defined on the stored normalized commands. This
deterministic adapter changes their interpretation by the environment.
"""
from __future__ import annotations
import math
import numpy as np

def selected_parameterization(config):
    mode=(config or {}).get('model',{}).get('action_parameterization','polar')
    if not isinstance(mode,str) or mode not in ('polar','cartesian'):
        raise ValueError("action_parameterization must be 'polar' or 'cartesian'.")
    return mode

def check_checkpoint_parameterization(config, training_config):
    mode=selected_parameterization(config)
    if mode!=selected_parameterization(training_config):
        raise ValueError('Evaluation action parameterization differs from the checkpoint.')
    return mode

def physical_actions(normalized, max_speed, parameterization='polar'):
    a=np.asarray(normalized,dtype=np.float32)
    try:limit=float(max_speed)
    except (TypeError,ValueError) as exc:raise ValueError('max_speed must be positive and finite.') from exc
    if (a.ndim!=2 or a.shape[1]!=2 or not np.isfinite(a).all()
            or np.any(np.abs(a)>1.) or not np.isfinite(limit) or limit<=0):
        raise ValueError('Expected finite (B,2) commands in [-1,1] and positive max_speed.')
    if parameterization=='polar':
        # Preserve the baseline float32 operations, including their order.
        speed=(a[:,0]+1)*.5*limit
        heading=a[:,1]*math.pi
    elif parameterization=='cartesian':
        # Equivalent physical velocity: vmax*a / max(1, ||a||).
        length=np.hypot(a[:,0],a[:,1])
        speed=np.minimum(length,1.)*limit
        heading=np.where(length>0.,np.arctan2(a[:,1],a[:,0]),0.)
    else:
        raise ValueError('Unknown action parameterization.')
    return np.stack((speed,heading),axis=-1).astype(np.float32)
