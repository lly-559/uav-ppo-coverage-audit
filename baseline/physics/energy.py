"""Rotary-wing power and E1-E4 from Chen et al., PDF page 6, equation (14).

DOI: 10.1109/TITS.2024.3358010. Speeds use m/s, phase durations use seconds,
powers use W, and returned energies use J. Rotor parameters must be passed
explicitly from configuration; no experimental defaults are hidden here.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _finite_scalar(value: float, name: str, *, positive: bool = False) -> float:
    value = float(value)
    if not np.isfinite(value) or value < 0 or (positive and value == 0):
        requirement = "positive" if positive else "nonnegative"
        raise ValueError(f"{name} must be finite and {requirement}.")
    return value


def _link_counts(value, shape: tuple, name: str) -> np.ndarray:
    counts = np.asarray(value, dtype=np.float64)
    if counts.shape not in ((), shape):
        raise ValueError(f"{name} must be scalar or match the speed array shape.")
    if not np.isfinite(counts).all() or np.any(counts < 0) or np.any(counts != np.floor(counts)):
        raise ValueError(f"{name} must contain finite nonnegative integer counts.")
    return np.broadcast_to(counts, shape)


@dataclass(frozen=True)
class EnergyBreakdown:
    """Per-UAV phase energies, with the same shape as the input speed."""

    flight_j: np.ndarray
    hover_service_j: np.ndarray
    neighbor_j: np.ndarray
    control_j: np.ndarray
    total_j: np.ndarray


@dataclass(frozen=True)
class RotaryWingModel:
    profile_power_w: float
    induced_power_w: float
    tip_speed_m_s: float
    induced_velocity_m_s: float
    drag_ratio: float
    air_density_kg_m3: float
    rotor_solidity: float
    disc_area_m2: float

    def __post_init__(self):
        for name in ("profile_power_w", "induced_power_w", "drag_ratio"):
            object.__setattr__(self, name, _finite_scalar(getattr(self, name), name))
        for name in (
            "tip_speed_m_s", "induced_velocity_m_s", "air_density_kg_m3",
            "rotor_solidity", "disc_area_m2",
        ):
            object.__setattr__(self, name, _finite_scalar(getattr(self, name), name, positive=True))
        if self.rotor_solidity > 1:
            raise ValueError("rotor_solidity must be in (0, 1].")

    def power_w(self, speed_m_s) -> np.ndarray:
        """Equation (14); hover at v=0 costs profile_power + induced_power."""
        speed = np.asarray(speed_m_s, dtype=np.float64)
        if not np.isfinite(speed).all() or np.any(speed < 0):
            raise ValueError("speed_m_s must be finite and nonnegative.")
        profile = self.profile_power_w * (1.0 + 3.0 * speed**2 / self.tip_speed_m_s**2)
        x = speed**2 / (2.0 * self.induced_velocity_m_s**2)
        # sqrt(sqrt(1+x^2)-x) = 1/sqrt(sqrt(1+x^2)+x).
        # The rationalized form avoids losing induced power by cancellation.
        induced = self.induced_power_w / np.sqrt(np.hypot(1.0, x) + x)
        drag = (
            0.5 * self.drag_ratio * self.air_density_kg_m3
            * self.rotor_solidity * self.disc_area_m2 * speed**3
        )
        return profile + induced + drag

    def energy_joules(
        self,
        speed_m_s,
        *,
        poi_links,
        neighbor_links,
        flight_seconds: float,
        hover_seconds: float,
        transmit_power_w: float,
        control_power_w: float,
    ) -> EnergyBreakdown:
        """E1-E4, with radio energy charged for the supplied link attempts.

        The caller counts attempted PoI/neighbor transmissions; a failed
        transmission still consumes power. PoI radio cost is charged during
        hovering, neighbor radio and control cost during both phases. No
        decision duration is added, following the paper's negligible-time
        assumption. Battery exhaustion and dead UAVs are handled by the
        environment, which must choose feasible durations before this call.
        """
        speed = np.asarray(speed_m_s, dtype=np.float64)
        flying_power = self.power_w(speed)
        pois = _link_counts(poi_links, speed.shape, "poi_links")
        neighbors = _link_counts(neighbor_links, speed.shape, "neighbor_links")
        flight_time = _finite_scalar(flight_seconds, "flight_seconds")
        hover_time = _finite_scalar(hover_seconds, "hover_seconds")
        tx_power = _finite_scalar(transmit_power_w, "transmit_power_w")
        control_power = _finite_scalar(control_power_w, "control_power_w")
        slot_time = flight_time + hover_time
        flight = flying_power * flight_time
        hover = (self.profile_power_w + self.induced_power_w + pois * tx_power) * hover_time
        neighbor = neighbors * tx_power * slot_time
        control = np.full(speed.shape, control_power * slot_time, dtype=np.float64)
        total = flight + hover + neighbor + control
        return EnergyBreakdown(flight, hover, neighbor, control, total)
