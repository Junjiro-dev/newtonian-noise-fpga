"""Wave directions, polarisations and the Newtonian-noise formula."""

import numpy as np
from scipy.constants import G


def unit_vectors(rng: np.random.Generator, n: int) -> np.ndarray:
    """Draw n isotropic unit vectors, shape (n, 3)."""
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def transverse_polarisation(rng: np.random.Generator, k_hat: np.ndarray) -> np.ndarray:
    """Draw unit vectors uniformly in the plane orthogonal to each row of k_hat."""
    v = rng.normal(size=k_hat.shape)
    v -= np.sum(v * k_hat, axis=1, keepdims=True) * k_hat
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def nn_acceleration_x(xi_p_x: np.ndarray, xi_s_x: np.ndarray, rho0: float) -> np.ndarray:
    """Seismic Newtonian-noise acceleration along x at a test mass in a small spherical cavern.

    Small-cavity approximation (R_cavern << lambda, no wall scattering) in an
    infinite homogeneous medium:
        a_x = (4 pi / 3) G rho0 (2 xi_P,x - xi_S,x)
    from the bulk P-wave density perturbation (+4 pi G rho0 xi_P,x) and the
    cavern-wall displacement term (-(4 pi / 3) G rho0 (xi_P,x + xi_S,x)).

    References: J. Harms, "Terrestrial gravity fluctuations", Living Rev. Relativ.
    22, 6 (2019), Sec. 3.3, doi:10.1007/s41114-019-0022-2; J. Kelleter et al.,
    NNNN, arXiv:2606.19907 (2026), Sec. 2, Eqs. (3)-(4).
    """
    return G * rho0 * (8 * np.pi / 3 * xi_p_x - 4 * np.pi / 3 * xi_s_x)
