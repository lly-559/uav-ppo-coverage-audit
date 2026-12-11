"""A deterministic, observation-only least-covered/nearest-PoI rule.

Each UAV acts independently using its own state and the PoI fields available
to PPO. Neighbor observations and the other rows of own are not consulted.
This heuristic neither estimates link success nor plans future trajectories.
"""

from __future__ import annotations

import numpy as np


def greedy_actions(obs, *, map_size: float, max_speed: float, flight_seconds: float):
    """Return physical (speed in m/s, heading in radians) actions of shape (B,2).

Choose minimum cumulative PoI coverage rate, then minimum distance. Break
remaining ties by coordinates (x then y), so reordering PoIs is harmless.
Move towards the selected PoI centre without flying past it in one slot.
Positive energy allows movement; depletion and zero distance return (0,0).
The environment still decides energy feasibility and communication success.
"""
    geometry = []
    for name, value in (("map_size", map_size), ("max_speed", max_speed),
                        ("flight_seconds", flight_seconds)):
        try:
            scalar = float(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be a finite positive scalar.") from exc
        if not np.isfinite(scalar) or scalar <= 0:
            raise ValueError(f"{name} must be a finite positive scalar.")
        geometry.append(scalar)
    scale, speed_limit, duration = geometry

    own, poi, _ = obs
    own = np.asarray(own, dtype=np.float64)
    poi = np.asarray(poi, dtype=np.float64)
    if own.ndim != 2 or own.shape[1] != 4 or own.shape[0] < 1:
        raise ValueError("own must have nonempty shape (B,4).")
    batch = own.shape[0]
    if poi.ndim == 2:
        if poi.shape[1] != 4 or poi.shape[0] < 1:
            raise ValueError("poi must have nonempty shape (K,4) or (B,K,4).")
        poi = np.broadcast_to(poi, (batch, *poi.shape))
    elif poi.ndim != 3 or poi.shape[0] != batch or poi.shape[1] < 1 or poi.shape[2] != 4:
        raise ValueError("poi must have nonempty shape (K,4) or (B,K,4).")
    if not np.isfinite(own).all() or not np.isfinite(poi).all():
        raise ValueError("Own and PoI observations must be finite.")

    actions = np.zeros((batch, 2), dtype=np.float32)
    for index, (state, points) in enumerate(zip(own, poi)):
        if state[0] <= 0:
            continue
        delta = (points[:, :2] - state[1:3]) * scale
        distance_squared = np.square(delta).sum(axis=-1)
        # np.lexsort uses its last key as the primary ordering key.
        target = np.lexsort((points[:, 1], points[:, 0], distance_squared, points[:, 2]))[0]
        distance = np.sqrt(distance_squared[target])
        if distance == 0:
            continue
        actions[index, 0] = min(speed_limit, distance / duration)
        actions[index, 1] = np.arctan2(delta[target, 1], delta[target, 0])
    return actions
