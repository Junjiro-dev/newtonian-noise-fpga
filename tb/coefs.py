"""Coefficient sets for the Wiener RTL tests (selected by WIENER_COEFS)."""

import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TAPS = 16


def coef_set(name: str | None = None) -> tuple[np.ndarray, int, int]:
    """(coef, coef_frac, taps) for 'trained', 'random' or 'max'."""
    name = name or os.environ["WIENER_COEFS"]
    if name == "trained":
        c = json.loads((ROOT / "build/gen/wiener_coeffs.json").read_text())
        return np.array(c["coef"]), c["coef_frac"], c["taps"]
    if name == "random":
        return np.random.default_rng(0).integers(-(2**17), 2**17, TAPS * 24), 20, TAPS
    if name == "max":
        return np.full(TAPS * 24, 2**17 - 1), 17, TAPS
    raise ValueError(name)
