import numpy as np

from etnn.simulate import Segment
from etnn.windows import Scales, fit_scales, make_windows


def test_window_ordering():
    sensors = np.arange(5 * 24).reshape(5, 24).astype(float)
    seg = Segment(sensors=sensors, clean=sensors.copy(), nn=np.arange(5.0))
    X, y = make_windows([seg], Scales(1.0, 1.0), taps=3)
    assert X.shape == (3, 72)
    assert X[0, 0 * 24 + 5] == seg.sensors[2, 5]
    assert X[0, 2 * 24 + 5] == seg.sensors[0, 5]
    assert y[0] == 2.0


def test_fit_scales():
    rng = np.random.default_rng(0)
    seg = Segment(sensors=3.0 * rng.normal(size=(1000, 24)), clean=np.zeros((1000, 24)), nn=0.5 * rng.normal(size=1000))
    s = fit_scales([seg])
    assert np.isclose(s.x, 3.0, rtol=0.05)
    assert np.isclose(s.y, 0.5, rtol=0.1)
