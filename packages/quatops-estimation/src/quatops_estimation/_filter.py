"""Shared linear algebra for local body-error filters."""

from dataclasses import dataclass
from math import isfinite

import numpy as np
from numpy.typing import ArrayLike

from quatops.python import hamilton


def vector(value: ArrayLike) -> np.ndarray:
    array = np.asarray(value)
    if (
        array.shape != (3,)
        or array.dtype.kind not in "iuf"
        or not np.isfinite(array).all()
    ):
        raise ValueError("expected three finite real components")
    return array.astype(float, copy=False)


def components(value: np.ndarray) -> hamilton.Vector:
    x, y, z = value
    return float(x), float(y), float(z)


def covariance(value: np.ndarray, size: int) -> np.ndarray:
    p = np.asarray(value)
    if p.shape != (size, size) or p.dtype.kind not in "iuf" or not np.isfinite(p).all():
        raise ValueError(f"expected a finite real {size}x{size} covariance")
    p = p.astype(float, copy=False)
    tolerance = 64 * np.finfo(float).eps * np.max(np.abs(p))
    if np.max(np.abs(p - p.T)) > tolerance:
        raise ValueError("covariance must be symmetric")
    p = 0.5 * p + 0.5 * p.T
    if np.linalg.eigvalsh(p)[0] < -tolerance:
        raise ValueError("covariance must be positive semidefinite")
    p.flags.writeable = False
    return p


def van_loan(prior: np.ndarray, f: np.ndarray, q: np.ndarray, dt: float) -> np.ndarray:
    """Propagate covariance under frozen dynamics and continuous noise intensity."""
    from scipy.linalg import expm  # noqa: PLC0415 - optional van-loan extra

    n = len(prior)
    block = expm(dt * np.block([[f, q], [np.zeros_like(f), -f.T]]))
    phi = block[:n, :n]
    return phi @ prior @ phi.T + block[:n, n:] @ phi.T


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Correction:
    delta: np.ndarray
    covariance: np.ndarray


def correct(
    p: np.ndarray,
    residual: np.ndarray,
    jacobian: np.ndarray,
    std: float,
    max_nis: float | None,
    *,
    angle: slice,
) -> Correction | None:
    """Gate a 3D innovation, then apply Joseph form and the local reset."""
    if not isfinite(std) or std <= 0:
        raise ValueError("observation standard deviation must be finite and positive")
    noise = std**2 * np.eye(3)
    cross = p @ jacobian.T
    innovation = jacobian @ cross + noise
    if max_nis is not None:
        if not isfinite(max_nis) or max_nis < 0:
            raise ValueError("max_nis must be finite and nonnegative")
        whitened = np.linalg.solve(np.linalg.cholesky(innovation), residual)
        nis = float(whitened @ whitened)
        if not isfinite(nis) or nis > max_nis:
            return None
    gain = np.linalg.solve(innovation, cross.T).T
    delta = gain @ residual
    # Joseph form (Solà §6.1), then transport all blocks to the new tangent.
    a = np.eye(len(p)) - gain @ jacobian
    posterior = a @ p @ a.T + gain @ noise @ gain.T
    reset = np.eye(len(p))
    reset[angle, angle] = hamilton.so3_right_jacobian(delta[angle])
    # A large covariance reduction after an outage can amplify roundoff
    # relative to the posterior. Restore the symmetry of the congruence
    # here, leaving the public input and positive-semidefinite checks intact.
    transported = reset @ posterior @ reset.T
    return Correction(delta=delta, covariance=0.5 * transported + 0.5 * transported.T)


def gaussian_log_likelihood(nis: float, factor: np.ndarray) -> float:
    """Gaussian log density from the lower triangular innovation factor."""
    return float(
        -0.5 * (nis + len(factor) * np.log(2 * np.pi)) - np.log(np.diag(factor)).sum()
    )
