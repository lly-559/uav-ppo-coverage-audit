"""Scale the complete randomly initialized actor head once, before training."""
from __future__ import annotations
import math
import numbers

def _scale(value):
    if isinstance(value,bool) or not isinstance(value,numbers.Real) or not math.isfinite(value) or not 0<value<=1:
        raise ValueError('actor_init_scale must be finite and in (0,1].')
    return float(value)

def selected_actor_init_scale(config):
    return _scale((config or {}).get('model',{}).get('actor_init_scale',1.))

def check_checkpoint_actor_init_scale(config,training_config):
    requested=selected_actor_init_scale(config)
    if requested!=selected_actor_init_scale(training_config):
        raise ValueError('Evaluation initialization label differs from the checkpoint.')
    return requested

def initialize_actor(agent,scale):
    """Preserve RNG, critic, extractor and std; never apply to a loaded policy."""
    scale=_scale(scale)
    if getattr(agent,'_actor_initialization_applied',False):
        raise ValueError('Actor initialization has already been applied.')
    if agent.optimizer.state:
        raise ValueError('Actor initialization requires a fresh optimizer.')
    if scale!=1.:
        import torch
        with torch.no_grad():
            agent.actor.weight.mul_(scale)
            agent.actor.bias.mul_(scale)
    agent._actor_initialization_applied=True
