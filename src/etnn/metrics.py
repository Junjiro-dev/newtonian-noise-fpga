"""Cancellation metrics: ASD, band-averaged suppression, per-segment residual."""

import numpy as np
from scipy.signal import welch


def asd(x: np.ndarray, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Welch amplitude spectral density (nperseg 512) along the last axis, PSD averaged over rows."""
    f, p = welch(x, fs=fs, nperseg=512)
    return f, np.sqrt(p.reshape(-1, len(f)).mean(axis=0))


def suppression(nn: np.ndarray, residual: np.ndarray, fs: float, band: tuple[float, float]) -> float:
    """sqrt(mean PSD_nn / mean PSD_residual) over the frequency band."""
    f, a_nn = asd(nn, fs)
    _, a_res = asd(residual, fs)
    sel = (f >= band[0]) & (f <= band[1])
    return float(np.sqrt(np.mean(a_nn[sel] ** 2) / np.mean(a_res[sel] ** 2)))


def segment_residuals(nn_segments, residual_segments) -> np.ndarray:
    """rms(residual) / rms(nn) for each segment."""
    rms = lambda x: np.sqrt(np.mean(np.square(x)))  # noqa: E731
    return np.array([rms(r) / rms(n) for n, r in zip(nn_segments, residual_segments)])
