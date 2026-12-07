"""Normalisation and sliding input windows shared by all filters."""

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from etnn.simulate import Segment


@dataclass
class Scales:
    x: float  # global std of sensor readings
    y: float  # global std of NN


def fit_scales(segments: list[Segment]) -> Scales:
    """Global standard deviations of sensors and NN over all segments."""
    return Scales(
        x=float(np.concatenate([s.sensors.ravel() for s in segments]).std()),
        y=float(np.concatenate([s.nn for s in segments]).std()),
    )


def make_windows(segments: list[Segment], scales: Scales, taps: int) -> tuple[np.ndarray, np.ndarray]:
    """Windows X[m, tap*24 + ch] = sensors[t - tap, ch] / scales.x and targets y[m] = nn[t] / scales.y.

    Tap 0 is the newest sample; t runs from taps-1 to T-1 in each segment.
    """
    xs, ys = [], []
    for s in segments:
        w = sliding_window_view(s.sensors, taps, axis=0)[:, :, ::-1]  # (M, 24, taps), newest first
        xs.append((w.transpose(0, 2, 1).reshape(len(w), -1) / scales.x).astype(np.float32))
        ys.append((s.nn[taps - 1 :] / scales.y).astype(np.float32))
    return np.concatenate(xs), np.concatenate(ys)
