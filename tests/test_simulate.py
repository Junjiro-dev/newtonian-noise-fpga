import dataclasses

import numpy as np

from etnn.config import load_config
from etnn.physics import nn_acceleration_x
from etnn.simulate import segment_from_waves, sensor_positions, simulate_segment, waves_field

CFG = load_config("configs/default.toml")
X_HAT = np.array([1.0, 0.0, 0.0])


def p_wave(f0=2.0):
    return {"kind": "P", "k_hat": X_HAT, "pol": X_HAT, "f0": f0, "phase": 0.0, "t0": 0.0, "sigma_t": np.inf}


def test_p_wave_moves_along_k():
    seg = segment_from_waves(CFG, [p_wave()], np.random.default_rng(0))
    clean = seg.clean.reshape(-1, 8, 3)
    assert np.allclose(clean[:, :, 1:], 0.0, atol=1e-20)
    assert np.abs(clean[:, :, 0]).max() > 0


def test_travel_time_delay():
    seg = segment_from_waves(CFG, [p_wave()], np.random.default_rng(0))
    pos = sensor_positions(CFG)
    minus = seg.clean[:, 3 * np.flatnonzero(pos[:, 0] < 0)[0]]
    plus = seg.clean[:, 3 * np.flatnonzero(pos[:, 0] > 0)[0]]
    lags = np.arange(-15, 16)
    n = len(plus)
    corr = [np.dot(plus[15 + lag : n - 15 + lag], minus[15 : n - 15]) for lag in lags]
    expected = 2 * CFG.array.half_side / CFG.rock.c_p * CFG.data.fs
    assert abs(lags[np.argmax(corr)] - expected) <= 1


def test_nn_matches_formula():
    rng = np.random.default_rng(3)
    s_pol = np.array([0.6, 0.8, 0.0])
    waves = [
        p_wave(3.0),
        {"kind": "S", "k_hat": np.array([0.0, 0.0, 1.0]), "pol": s_pol, "f0": 5.0, "phase": 1.0, "t0": 0.0, "sigma_t": np.inf},
    ]
    seg = segment_from_waves(CFG, waves, rng)
    t = np.arange(len(seg.nn)) / CFG.data.fs
    xi_p, xi_s = waves_field(CFG, waves, t, np.zeros((1, 3)))
    expected = nn_acceleration_x(xi_p[:, 0, 0], xi_s[:, 0, 0], CFG.rock.rho0)
    assert np.allclose(seg.nn, expected, rtol=1e-12, atol=0)
    assert np.abs(xi_s[:, 0, 0]).max() > 0


def test_snr():
    seg = simulate_segment(CFG, "stationary", np.random.default_rng(4))
    ratio = np.std(seg.sensors - seg.clean, axis=0) / np.std(seg.clean, axis=0)
    assert np.allclose(ratio, 1 / CFG.array.snr, rtol=0.1)


def test_transient_is_quiet_between_packets():
    cfg = dataclasses.replace(CFG, data=dataclasses.replace(CFG.data, packet_rate=2 / CFG.data.segment_s))
    seg = simulate_segment(cfg, "transient", np.random.default_rng(5))
    peak = np.abs(seg.nn).max()
    assert peak > 0
    assert np.mean(np.abs(seg.nn) < 1e-3 * peak) > 0.5


def test_directions_upper_hemisphere():
    from etnn.simulate import draw_waves

    rng = np.random.default_rng(6)
    waves = [w for _ in range(20) for w in draw_waves(CFG, "stationary", rng)]
    k = np.array([w["k_hat"] for w in waves])
    assert np.all(k[:, 2] >= 0)
    assert np.allclose(np.linalg.norm(k, axis=1), 1.0)
