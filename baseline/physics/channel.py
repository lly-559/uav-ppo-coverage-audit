"""A2G channel terms from Chen et al., DOI 10.1109/TITS.2024.3358010.

Equations (5), (6), and (10)-(13), PDF page 5. Distances/heights are in metres;
path loss is in dB. The frequency input is Hz, converted to GHz for (5).
LoS parameters d0/p1 must be supplied explicitly because the paper does
not give their values. The environment must supply the physical coverage
mask and active UAVs; communication success is a separate delay test.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _positive_scalar(value: float, name: str) -> float:
    value = float(value)
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive.")
    return value


def los_probability(horizontal_distance_m, *, d0_m: float, p1_m: float):
    """Equation (6); define the threshold equality by its continuous limit.

Horizontal distance, d0 and p1 all use metres. A distance of zero has
probability one and never enters a division by zero. No random channel
draw is made: later throughput calculations use both channel states.
"""
    d0 = _positive_scalar(d0_m, "d0_m")
    p1 = _positive_scalar(p1_m, "p1_m")
    distance = np.asarray(horizontal_distance_m, dtype=np.float64)
    if not np.isfinite(distance).all() or np.any(distance < 0):
        raise ValueError("horizontal_distance_m must be finite and nonnegative.")
    # For r <= d0 this ratio is one, so the entire expression is one.
    ratio = d0 / np.maximum(distance, d0)
    return ratio + np.exp(-distance / p1) * (1.0 - ratio)


def a2g_path_loss_db(
    distance_3d_m, *, height_m: float, carrier_frequency_hz: float
):
    """Equation (5), returning (LoS loss, NLoS loss) with input shape.

Use slant distance sqrt(horizontal_distance**2 + height**2), not the
horizontal distance, in this formula. Heights and carriers are constant
across the supplied links. No fading, shadowing or antenna gain is added.
"""
    height = _positive_scalar(height_m, "height_m")
    frequency = _positive_scalar(carrier_frequency_hz, "carrier_frequency_hz")
    distance = np.asarray(distance_3d_m, dtype=np.float64)
    if not np.isfinite(distance).all() or np.any(distance < height):
        raise ValueError("distance_3d_m must be finite and at least height_m.")
    log_height = np.log10(height)
    log_distance = np.log10(distance)
    frequency_term = 20.0 * np.log10(frequency / 1e9)
    los = 30.9 + (22.25 - 0.5 * log_height) * log_distance + frequency_term
    nlos_candidate = (
        32.4 + (43.2 - 7.6 * log_height) * log_distance + frequency_term
    )
    return los, np.maximum(los, nlos_candidate)


@dataclass(frozen=True)
class A2GLinkMetrics:
    """Every array has shape (number of UAVs, number of PoIs)."""

    interference_w: np.ndarray
    sinr_los: np.ndarray
    sinr_nlos: np.ndarray
    spectral_efficiency: np.ndarray  # bits/s/Hz, R in paper equation (12)
    rate_bps: np.ndarray
    delay_seconds: np.ndarray  # infinity represents an unusable link
    success: np.ndarray


def a2g_link_metrics(
    p_los,
    loss_los_db,
    loss_nlos_db,
    physical_coverage,
    *,
    transmit_power_w: float,
    noise_power_w: float,
    bandwidth_hz: float,
    packet_bits: float,
    delay_threshold_seconds: float,
) -> A2GLinkMetrics:
    """Paper equations (10)-(13), using expected LoS/NLoS interference.

    Engineering assumption: every active UAV in a PoI's geometric range
    transmits on the same frequency resource. All these candidate links
    contribute interference even if a delay test later fails. The serving
    UAV's own signal is excluded. Bandwidth is fixed per link (no resource
    scheduler), and there is no unique UAV association or channel draw.
    The paper's R is spectral efficiency; multiplying by bandwidth gives
    bits/s. A covered link succeeds only when its delay is strictly less
    than the configured threshold. No zero-rate link can succeed.
    """
    probability = np.asarray(p_los, dtype=np.float64)
    los_db = np.asarray(loss_los_db, dtype=np.float64)
    nlos_db = np.asarray(loss_nlos_db, dtype=np.float64)
    physical = np.asarray(physical_coverage, dtype=bool)
    shape = probability.shape
    if probability.ndim != 2 or shape[0] < 1:
        raise ValueError("Link arrays must have shape (UAVs, PoIs), with UAVs >= 1.")
    if los_db.shape != shape or nlos_db.shape != shape or physical.shape != shape:
        raise ValueError("All link arrays must have the same (UAVs, PoIs) shape.")
    if not np.isfinite(probability).all() or np.any((probability < 0) | (probability > 1)):
        raise ValueError("p_los must be finite and in [0, 1].")
    for loss in (los_db, nlos_db):
        if not np.isfinite(loss).all() or np.any(loss < 0):
            raise ValueError("Path losses in dB must be finite and nonnegative.")
    power = float(transmit_power_w)
    if not np.isfinite(power) or power < 0:
        raise ValueError("transmit_power_w must be finite and nonnegative.")
    noise = _positive_scalar(noise_power_w, "noise_power_w")
    bandwidth = _positive_scalar(bandwidth_hz, "bandwidth_hz")
    bits = _positive_scalar(packet_bits, "packet_bits")
    threshold = _positive_scalar(delay_threshold_seconds, "delay_threshold_seconds")

    los_power = power * np.power(10.0, -los_db / 10.0)
    nlos_power = power * np.power(10.0, -nlos_db / 10.0)
    expected_power = (probability * los_power + (1.0 - probability) * nlos_power) * physical
    # Sum other UAVs without total - own, which can erase a weak interferer.
    interference = np.zeros(shape, dtype=np.float64)
    interference[1:] += np.cumsum(expected_power, axis=0)[:-1]
    interference[:-1] += np.cumsum(expected_power[::-1], axis=0)[::-1][1:]
    denominator = interference + noise
    sinr_los = np.where(physical, los_power / denominator, 0.0)
    sinr_nlos = np.where(physical, nlos_power / denominator, 0.0)
    spectral_efficiency = (
        probability * np.log1p(sinr_los) + (1.0 - probability) * np.log1p(sinr_nlos)
    ) / np.log(2.0)
    rate = bandwidth * spectral_efficiency
    delay = np.full(shape, np.inf, dtype=np.float64)
    np.divide(bits, rate, out=delay, where=rate > 0)
    success = physical & (delay < threshold)
    return A2GLinkMetrics(
        interference, sinr_los, sinr_nlos, spectral_efficiency, rate, delay, success
    )
