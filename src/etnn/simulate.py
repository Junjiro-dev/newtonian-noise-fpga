"""Plane body-wave scenarios: seismometer array readings and Newtonian noise.

Toy setup after NNNN (Kelleter et al., arXiv:2606.19907): infinite homogeneous
rock, plane P and S waves, 8 three-axis sensors on cube corners, mirror at origin.
"""

import itertools
from dataclasses import dataclass
from typing import Literal

import numpy as np

from etnn.config import Config
from etnn.physics import nn_acceleration_x, transverse_polarisation, unit_vectors

Scenario = Literal["stationary", "transient"]


@dataclass
class Segment:
    sensors: np.ndarray  # (T, 24) noisy displacement, channel = 3 * sensor + axis
    clean: np.ndarray  # (T, 24) noise-free displacement
    nn: np.ndarray  # (T,) NN acceleration along x at the origin


def sensor_positions(cfg: Config) -> np.ndarray:
    """Cube corners (+-h, +-h, +-h), shape (8, 3)."""
    h = cfg.array.half_side
    return np.array(list(itertools.product((-h, h), repeat=3)))


def waveform(tau: np.ndarray, f0: float, phase: float, t0: float, sigma_t: float) -> np.ndarray:
    """Cosine (sigma_t = inf) or Gaussian wave packet centred at t0."""
    if np.isinf(sigma_t):
        return np.cos(2 * np.pi * f0 * tau + phase)
    return np.exp(-((tau - t0) ** 2) / (2 * sigma_t**2)) * np.cos(2 * np.pi * f0 * (tau - t0) + phase)


def waves_field(cfg: Config, waves: list[dict], t: np.ndarray, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """P and S displacement at positions, each of shape (T, n_pos, 3)."""
    fields = {"P": np.zeros((len(t), len(positions), 3)), "S": np.zeros((len(t), len(positions), 3))}
    for w in waves:
        c = cfg.rock.c_p if w["kind"] == "P" else cfg.rock.c_s
        tau = t[:, None] - positions @ w["k_hat"] / c
        s = waveform(tau, w["f0"], w["phase"], w["t0"], w["sigma_t"])
        fields[w["kind"]] += cfg.data.amplitude * s[:, :, None] * w["pol"]
    return fields["P"], fields["S"]


def segment_from_waves(cfg: Config, waves: list[dict], rng: np.random.Generator) -> Segment:
    """Sensor readings (with white self-noise at cfg.array.snr) and NN for a wave list."""
    t = np.arange(int(cfg.data.segment_s * cfg.data.fs)) / cfg.data.fs
    positions = np.vstack([sensor_positions(cfg), np.zeros((1, 3))])
    xi_p, xi_s = waves_field(cfg, waves, t, positions)
    clean = (xi_p + xi_s)[:, :8].reshape(len(t), 24)
    nn = nn_acceleration_x(xi_p[:, 8, 0], xi_s[:, 8, 0], cfg.rock.rho0)
    noise = rng.normal(size=clean.shape) * clean.std(axis=0) / cfg.array.snr
    return Segment(sensors=clean + noise, clean=clean, nn=nn)


def draw_waves(cfg: Config, scenario: Scenario, rng: np.random.Generator) -> list[dict]:
    """Random plane waves (stationary) or Gaussian packets (transient)."""
    d = cfg.data
    if scenario == "stationary":
        n = d.n_stationary_waves
        t0 = np.zeros(n)
        sigma_t = np.full(n, np.inf)
    else:
        n = rng.poisson(d.packet_rate * d.segment_s)
        t0 = rng.uniform(0, d.segment_s, n)
        sigma_t = 1 / (2 * np.pi * rng.uniform(d.sigma_f_min, d.sigma_f_max, n))
    k_hat = unit_vectors(rng, n)
    k_hat[:, 2] = np.abs(k_hat[:, 2])  # upper hemisphere, cos(theta) in [0, 1) as NNNN Table 1
    is_p = rng.random(n) < d.p_fraction
    pol = np.where(is_p[:, None], k_hat, transverse_polarisation(rng, k_hat))
    f0 = rng.uniform(d.f_min, d.f_max, n)
    phase = rng.uniform(0, 2 * np.pi, n) if scenario == "stationary" else np.zeros(n)
    return [
        {"kind": "P" if is_p[i] else "S", "k_hat": k_hat[i], "pol": pol[i], "f0": f0[i],
         "phase": phase[i], "t0": t0[i], "sigma_t": sigma_t[i]}
        for i in range(n)
    ]


def simulate_segment(cfg: Config, scenario: Scenario, rng: np.random.Generator) -> Segment:
    """One random segment of the given scenario."""
    return segment_from_waves(cfg, draw_waves(cfg, scenario, rng), rng)


def simulate(cfg: Config, scenario: Scenario, n_segments: int, seed: int) -> list[Segment]:
    """Independent segments of one scenario from a seeded generator."""
    rng = np.random.default_rng(seed)
    return [simulate_segment(cfg, scenario, rng) for _ in range(n_segments)]
