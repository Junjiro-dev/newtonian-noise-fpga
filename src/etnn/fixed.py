"""Signed fixed-point helpers: round half-up, saturate."""

import numpy as np


def saturate(x: np.ndarray, bits: int) -> np.ndarray:
    """Clip integers to the signed range of `bits`."""
    return np.clip(x, -(1 << (bits - 1)), (1 << (bits - 1)) - 1)


def quantize(x: np.ndarray, frac: int, bits: int) -> np.ndarray:
    """Round x * 2**frac half-up and saturate to signed `bits`, as int64."""
    return saturate(np.floor(np.asarray(x, dtype=np.float64) * 2.0**frac + 0.5), bits).astype(np.int64)
