import re

import numpy as np

from etnn.fixed import quantize
from etnn.wiener import fit_wiener, quantize_coefficients, wiener_fixed, write_vhdl_package


def test_wiener_recovers_linear_filter():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(5000, 48))
    w_true = rng.normal(size=48)
    y = X @ w_true + 1e-3 * rng.normal(size=5000)
    w = fit_wiener(X, y, ridge=1e-6)
    assert np.max(np.abs(w - w_true)) < 1e-2


TAPS = 4


def test_coef_frac_uses_range():
    w = np.array([0.3, -0.1, 0.05])
    coef, coef_frac = quantize_coefficients(w)
    assert coef_frac == 18
    assert np.abs(coef).max() <= 2**17 - 1


def test_wiener_fixed_matches_float():
    rng = np.random.default_rng(0)
    frames = quantize(rng.normal(size=(2000, 24)), 12, 16)
    w = 0.05 * rng.normal(size=TAPS * 24)
    coef, coef_frac = quantize_coefficients(w)
    out = wiener_fixed(frames, coef, coef_frac, TAPS)
    x = frames / 4096
    ref = np.array([sum(w[tap * 24 : (tap + 1) * 24] @ x[t - tap] for tap in range(TAPS)) for t in range(TAPS - 1, 2000)])
    assert out.shape == (2000 - TAPS + 1,)
    assert np.max(np.abs(out / 4096 - ref)) < 2 / 4096 + 24 * TAPS * 2.0**-coef_frac


def test_wiener_fixed_saturates():
    coef = np.full(TAPS * 24, 2**17 - 1)
    frames = np.full((20, 24), 32767)
    assert np.all(wiener_fixed(frames, coef, 17, TAPS) == 32767)
    assert np.all(wiener_fixed(-frames, coef, 17, TAPS) == -32768)


def test_vhdl_package_roundtrip(build_tmp):
    coef = np.random.default_rng(1).integers(-(2**17), 2**17, TAPS * 24)
    path = build_tmp / "pkg.vhd"
    write_vhdl_package(coef, 20, TAPS, path)
    text = path.read_text()
    parsed = [int(v) for v in re.findall(r"to_signed\((-?\d+), 18\)", text)]
    assert parsed == coef.tolist()
    assert "constant COEF_FRAC : natural := 20;" in text
    assert "constant TAPS : natural := 4;" in text
