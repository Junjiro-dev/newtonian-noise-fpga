import numpy as np

from etnn.physics import nn_acceleration_x, transverse_polarisation, unit_vectors

G = 6.674e-11


def test_p_wave_coefficient():
    a = nn_acceleration_x(np.array([1e-9]), np.array([0.0]), rho0=3000.0)
    assert np.isclose(a[0], 8 * np.pi / 3 * G * 3000.0 * 1e-9, rtol=1e-6)


def test_s_wave_coefficient():
    a = nn_acceleration_x(np.array([0.0]), np.array([1e-9]), rho0=3000.0)
    assert np.isclose(a[0], -4 * np.pi / 3 * G * 3000.0 * 1e-9, rtol=1e-6)


def test_unit_vectors_isotropic():
    k = unit_vectors(np.random.default_rng(0), 20000)
    assert np.allclose(np.linalg.norm(k, axis=1), 1.0)
    assert np.all(np.abs(k.mean(axis=0)) < 0.02)


def test_polarisation_orthogonal():
    rng = np.random.default_rng(1)
    k = unit_vectors(rng, 1000)
    pol = transverse_polarisation(rng, k)
    assert np.all(np.abs(np.sum(pol * k, axis=1)) < 1e-12)
    assert np.allclose(np.linalg.norm(pol, axis=1), 1.0)
