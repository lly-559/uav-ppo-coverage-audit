"""One flight/hover slot using the channel and rotary-wing models.

Engineering choices for the discrete simulator: the active neighbor graph
is frozen at the start of a slot; all candidate PoI links share a channel.
An energy-limited flight stops early. An incomplete hover receives no
full-slot coverage credit, although its attempted transmissions cost energy.
Interference is constant during the planned hover (no time scheduler).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from physics.channel import a2g_link_metrics, a2g_path_loss_db, los_probability
from physics.energy import RotaryWingModel


def _scalar(value, name, *, positive=False):
    value = float(value)
    if not np.isfinite(value) or value < 0 or (positive and value == 0):
        requirement = "positive" if positive else "nonnegative"
        raise ValueError(f"{name} must be finite and {requirement}.")
    return value


@dataclass(frozen=True)
class PhysicalSlot:
    positions: np.ndarray
    remaining_energy_j: np.ndarray
    out_of_bounds: np.ndarray
    diagnostics: dict


class CoveragePhysics:
    """All physical parameters come from the supplied environment config."""

    def __init__(self, config, *, flight_seconds, cover_range, comm_range):
        self.flight_seconds = _scalar(flight_seconds, "flight_seconds")
        self.cover_range = _scalar(cover_range, "cover_range")
        self.comm_range = _scalar(comm_range, "comm_range")
        try:
            channel = config["channel"]
            energy = config["energy"]
            self.height_m = _scalar(channel["height_m"], "height_m", positive=True)
            self.carrier_frequency_hz = _scalar(
                channel["carrier_frequency_hz"], "carrier_frequency_hz", positive=True
            )
            self.d0_m = _scalar(channel["d0_m"], "d0_m", positive=True)
            self.p1_m = _scalar(channel["p1_m"], "p1_m", positive=True)
            self.link_parameters = {
                name: _scalar(channel[name], name, positive=name != "transmit_power_w")
                for name in (
                    "transmit_power_w", "noise_power_w", "bandwidth_hz",
                    "packet_bits", "delay_threshold_seconds",
                )
            }
            self.hover_seconds = _scalar(
                energy["hover_seconds"], "hover_seconds", positive=True
            )
            self.control_power_w = _scalar(energy["control_power_w"], "control_power_w")
            self.rotor = RotaryWingModel(**energy["rotor"])
        except (KeyError, TypeError) as exc:
            raise ValueError("physics_config requires complete channel and energy sections.") from exc

    @staticmethod
    def empty_diagnostics(uavs, pois):
        diagnostics = {
            "physical_coverage": np.zeros((uavs, pois), dtype=bool),
            "communication_success": np.zeros((uavs, pois), dtype=bool),
            "link_rate_bps": np.zeros((uavs, pois), dtype=np.float64),
            "link_delay_seconds": np.full((uavs, pois), np.inf),
        }
        for name in (
            "flight_energy_j", "hover_service_energy_j", "neighbor_energy_j",
            "control_energy_j", "energy_step_j",
        ):
            diagnostics[name] = np.zeros(uavs, dtype=np.float64)
        return diagnostics

    @staticmethod
    def _phase_fraction(available, required, eligible):
        fraction = np.ones_like(available)
        np.divide(available, required, out=fraction, where=required > 0)
        return np.where(eligible, np.minimum(fraction, 1.0), 0.0)

    def transition(self, positions, poi_positions, energy_j, speed, angle, *, map_size):
        positions = np.asarray(positions, dtype=np.float64)
        poi_positions = np.asarray(poi_positions, dtype=np.float64)
        energy = np.asarray(energy_j, dtype=np.float64)
        speed = np.asarray(speed, dtype=np.float64)
        angle = np.asarray(angle, dtype=np.float64)
        active = energy > 0
        transmit_power = self.link_parameters["transmit_power_w"]

        # A2A visibility is the teaching interface's radius test, with both
        # endpoints alive. The start-of-slot graph fixes the E3 link count.
        neighbor_distance = np.linalg.norm(positions[:, None] - positions[None, :], axis=-1)
        neighbor_mask = (neighbor_distance <= self.comm_range) & active[:, None] & active[None, :]
        np.fill_diagonal(neighbor_mask, False)
        neighbor_count = neighbor_mask.sum(axis=1)
        flight_plan = self.rotor.energy_joules(
            speed, poi_links=0, neighbor_links=neighbor_count,
            flight_seconds=self.flight_seconds, hover_seconds=0.0,
            transmit_power_w=transmit_power, control_power_w=self.control_power_w,
        )
        flight_fraction = self._phase_fraction(energy, flight_plan.total_j, active)
        flight_spent = np.where(active, np.minimum(energy, flight_plan.total_j), 0.0)
        after_flight = np.maximum(energy - flight_spent, 0.0)
        flight_complete = active & (energy >= flight_plan.total_j)
        flight_time = self.flight_seconds * flight_fraction
        move = flight_time[:, None] * np.column_stack((speed * np.cos(angle), speed * np.sin(angle)))
        proposed = positions + move
        out_of_bounds = np.any((proposed < 0) | (proposed > map_size), axis=1)
        new_positions = np.clip(proposed, 0, map_size)

        distance = np.linalg.norm(new_positions[:, None] - poi_positions[None, :], axis=-1)
        physical = distance <= self.cover_range
        candidates = physical & (flight_complete & (after_flight > 0))[:, None]
        probability = los_probability(distance, d0_m=self.d0_m, p1_m=self.p1_m)
        los, nlos = a2g_path_loss_db(
            np.hypot(distance, self.height_m), height_m=self.height_m,
            carrier_frequency_hz=self.carrier_frequency_hz,
        )
        links = a2g_link_metrics(probability, los, nlos, candidates, **self.link_parameters)

        hover_plan = self.rotor.energy_joules(
            speed, poi_links=candidates.sum(axis=1), neighbor_links=neighbor_count,
            flight_seconds=0.0, hover_seconds=self.hover_seconds,
            transmit_power_w=transmit_power, control_power_w=self.control_power_w,
        )
        hover_eligible = flight_complete & (after_flight > 0)
        hover_fraction = self._phase_fraction(after_flight, hover_plan.total_j, hover_eligible)
        hover_spent = np.where(hover_eligible, np.minimum(after_flight, hover_plan.total_j), 0.0)
        hover_complete = hover_eligible & (after_flight >= hover_plan.total_j)
        success = links.success & hover_complete[:, None] & (links.delay_seconds <= self.hover_seconds)
        hover_time = self.hover_seconds * hover_fraction
        slot_time = flight_time + hover_time
        remaining = np.maximum(after_flight - hover_spent, 0.0)
        diagnostics = {
            "physical_coverage": physical,
            "communication_success": success,
            "link_rate_bps": links.rate_bps,
            "link_delay_seconds": links.delay_seconds,
            "flight_energy_j": flight_plan.flight_j * flight_fraction,
            "hover_service_energy_j": hover_plan.hover_service_j * hover_fraction,
            "neighbor_energy_j": neighbor_count * transmit_power * slot_time,
            "control_energy_j": self.control_power_w * slot_time,
            "energy_step_j": flight_spent + hover_spent,
        }
        return PhysicalSlot(new_positions, remaining, out_of_bounds, diagnostics)
