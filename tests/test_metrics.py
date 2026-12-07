import numpy as np

from etnn.metrics import segment_residuals, suppression


def test_suppression_identity():
    nn = np.random.default_rng(0).normal(size=8192)
    assert np.isclose(suppression(nn, 0.1 * nn, fs=64.0, band=(2.0, 20.0)), 10.0, rtol=0.01)


def test_segment_residual():
    rng = np.random.default_rng(1)
    nn = [rng.normal(size=1000) for _ in range(3)]
    assert np.allclose(segment_residuals(nn, [0.5 * x for x in nn]), 0.5)
