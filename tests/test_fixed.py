import numpy as np

from etnn.fixed import quantize


def test_quantize_rounds_half_up():
    assert quantize(np.array([0.5 / 4096, -0.5 / 4096]), 12, 16).tolist() == [1, 0]


def test_quantize_saturates():
    assert quantize(np.array([100.0, -100.0]), 12, 16).tolist() == [32767, -32768]
