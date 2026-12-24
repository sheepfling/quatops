"""Six-error attitude MEKF using Solà's local angular error (2017, §§5–6).

Hamilton wxyz maps body to world. The true attitude is q ⊗ Exp(δθ).
Covariance coordinates are [δθ_body (rad), δb_gyro (rad/s)].
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from math import hypot, isfinite, sin
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from quatops.python import hamilton

__all__ = ["Propagation", "State", "observe_attitude", "observe_vector", "predict"]


type Propagation = Literal["sola", "van_loan", "closed_form", "numba"]

_I3 = np.eye(3)
_I3.flags.writeable = False


def _vector(value: ArrayLike) -> np.ndarray:
    array = np.asarray(value)
    if (
        array.shape != (3,)
        or array.dtype.kind not in "iuf"
        or not np.isfinite(array).all()
    ):
        raise ValueError("expected three finite real components")
    return array.astype(float, copy=False)


@dataclass(frozen=True, eq=False)
class State:
    """Estimate after injection, with zero error mean.

    Construction normalizes the attitude and snapshots the symmetric 6×6
    covariance. The covariance is read-only. Compare estimates numerically because
    array equality returns an array of booleans.
    """

    attitude: hamilton.Quaternion
    bias: hamilton.Vector
    covariance: np.ndarray

    def __post_init__(self) -> None:
        """Normalize attitude and validate the covariance snapshot."""
        x, y, z = _vector(self.bias)
        p = np.asarray(self.covariance)
        if p.shape != (6, 6) or p.dtype.kind not in "iuf" or not np.isfinite(p).all():
            raise ValueError("expected a finite real 6x6 covariance")
        p = p.astype(float, copy=False)
        tolerance = 64 * np.finfo(float).eps * np.max(np.abs(p))
        if np.max(np.abs(p - p.T)) > tolerance:
            raise ValueError("covariance must be symmetric")
        p = 0.5 * p + 0.5 * p.T
        if np.linalg.eigvalsh(p)[0] < -tolerance:
            raise ValueError("covariance must be positive semidefinite")
        p.flags.writeable = False
        object.__setattr__(self, "attitude", hamilton.normalize(self.attitude))
        object.__setattr__(self, "bias", (float(x), float(y), float(z)))
        object.__setattr__(self, "covariance", p)


def predict(
    state: State,
    gyro: ArrayLike,
    *,
    dt: float,
    gyro_std: float,
    bias_walk_std: float,
    method: Propagation = "sola",
) -> State:
    """Propagate one held body rate in rad/s over positive dt in seconds.

    Supply per-sample gyro standard deviation (rad/s) and bias random walk
    ((rad/s)/sqrt(s)). Both are isotropic and independent.
    Only covariance propagation changes with method. The default uses Solà's
    short-step model. For the frozen linearized model, use closed_form with
    NumPy or van_loan with SciPy. The numba option compiles the closed-form
    covariance calculation on first use. It requires Numba and SciPy.
    """
    if not isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive")
    if not all(isfinite(s) and s >= 0 for s in (gyro_std, bias_walk_std)):
        raise ValueError("noise strengths must be finite and nonnegative")
    rate = _vector(gyro) - state.bias
    rotation = rate * dt
    step = hamilton.from_rotvec(rotation)
    if method in ("sola", "closed_form", "numba"):
        # Solà (260c,e), (261c,e), (263), (265), (269). The closed form
        # replaces the short-step bias coupling with its exact integral.
        transition = np.asarray(hamilton.to_rotation_matrix(step)).T
        coupling = (
            _I3
            if method == "sola"
            else np.asarray(hamilton.so3_right_jacobian(rotation))
        )
        bias_variance = bias_walk_std**2 * dt
        theta = 0.0
        axis_skew = None
        if method != "sola" and bias_variance:
            theta = hypot(*rotation)
            axis_skew = np.asarray(
                hamilton.skew_matrix(rotation / theta if theta else rotation)
            )
        propagate = (
            _compiled_covariance() if method == "numba" else _propagate_covariance
        )
        p = propagate(
            state.covariance,
            transition,
            coupling,
            float(dt),
            float((gyro_std * dt) ** 2),
            float(bias_variance),
            theta,
            axis_skew,
        )
    elif method == "van_loan":
        p = _van_loan(
            state.covariance,
            rate,
            dt=dt,
            gyro_std=gyro_std,
            bias_walk_std=bias_walk_std,
        )
    else:
        raise ValueError(f"unknown propagation method: {method!r}")
    return State(
        attitude=hamilton.multiply(state.attitude, step), bias=state.bias, covariance=p
    )


@cache
def _compiled_covariance() -> Callable[
    [
        np.ndarray,
        np.ndarray,
        np.ndarray,
        float,
        float,
        float,
        float,
        np.ndarray | None,
    ],
    np.ndarray,
]:
    """Load optional JIT dependencies only on an explicit numba prediction."""
    from numba import njit  # noqa: PLC0415 - optional performance extra

    compiled = njit(cache=True)(_propagate_covariance)
    if compiled is _propagate_covariance:
        raise RuntimeError("Numba prediction requires JIT compilation")
    return compiled


def _propagate_covariance(
    prior: np.ndarray,
    transition: np.ndarray,
    coupling: np.ndarray,
    dt: float,
    angle_variance: float,
    bias_variance: float,
    theta: float,
    k: np.ndarray | None,
) -> np.ndarray:
    """Apply the transition and noise, integrating bias walk when K is supplied."""
    f = np.eye(6)
    f[:3, :3] = transition
    f[:3, 3:] = -dt * coupling
    p = f @ prior @ f.T
    p[:3, :3] += angle_variance * _I3
    p[3:, 3:] += bias_variance * _I3
    if k is None:
        return p
    k2 = k @ k
    # u = (1 - sinc(theta)) / theta². Division amplifies cancellation near
    # zero. The first omitted series term is theta^12 / 15! below 0.25 rad.
    if theta < 0.25:
        x = theta * theta
        u = 1 / 6 - x * (
            1 / 120
            - x * (1 / 5040 - x * (1 / 362880 - x * (1 / 39916800 - x / 6227020800)))
        )
    else:
        u = (1 - sin(theta) / theta) / theta / theta
    half = theta / 2
    sinc_half = sin(half) / half if half else 1.0
    # Integrals of the attitude-bias transition and its squared norm.
    cross = (
        -bias_variance
        * dt
        * (0.5 * _I3 - (theta * u) * k + (0.5 - 0.5 * sinc_half**2) * k2)
    )
    p[:3, 3:] += cross
    p[3:, :3] += cross.T
    p[:3, :3] += bias_variance * dt**2 * (_I3 / 3 + (1 / 3 - 2 * u) * k2)
    return p


def _van_loan(
    prior: np.ndarray,
    rate: np.ndarray,
    *,
    dt: float,
    gyro_std: float,
    bias_walk_std: float,
) -> np.ndarray:
    """Integrate local angle and bias covariance at a constant corrected rate."""
    from scipy.linalg import expm  # noqa: PLC0415 - optional van-loan extra

    f = np.zeros((6, 6))
    f[:3, :3] = -np.asarray(hamilton.skew_matrix(rate))
    f[:3, 3:] = -_I3
    # Convert per-sample rate variance to continuous intensity. Bias walk
    # is already specified per sqrt(second). The noise sources are independent.
    q = np.diag([gyro_std**2 * dt] * 3 + [bias_walk_std**2] * 3)
    block = expm(dt * np.block([[f, q], [np.zeros_like(f), -f.T]]))
    phi = block[:6, :6]
    return phi @ prior @ phi.T + block[:6, 6:] @ phi.T


def _correct(
    state: State,
    residual: np.ndarray,
    jacobian: np.ndarray,
    std: float,
    max_nis: float | None,
) -> State:
    if not isfinite(std) or std <= 0:
        raise ValueError("observation standard deviation must be finite and positive")
    p = state.covariance
    noise = std**2 * np.eye(3)
    cross = p @ jacobian.T
    innovation = jacobian @ cross + noise
    if max_nis is not None:
        if not isfinite(max_nis) or max_nis < 0:
            raise ValueError("max_nis must be finite and nonnegative")
        whitened = np.linalg.solve(np.linalg.cholesky(innovation), residual)
        nis = float(whitened @ whitened)
        if not isfinite(nis) or nis > max_nis:
            return state
    gain = np.linalg.solve(innovation, cross.T).T
    delta = gain @ residual
    # Joseph form (Solà §6.1), then transport all blocks to the new tangent.
    a = np.eye(6) - gain @ jacobian
    posterior = a @ p @ a.T + gain @ noise @ gain.T
    reset = np.eye(6)
    reset[:3, :3] = hamilton.so3_right_jacobian(delta[:3])
    x, y, z = state.bias + delta[3:]
    return State(
        attitude=hamilton.boxplus(state.attitude, delta[:3], frame="body"),
        bias=(float(x), float(y), float(z)),
        covariance=reset @ posterior @ reset.T,
    )


def observe_vector(
    state: State,
    *,
    world: ArrayLike,
    body: ArrayLike,
    std: float,
    max_nis: float | None = None,
) -> State:
    """Fuse a body measurement of a known nonzero world vector.

    Use the same physical units for both vectors and the per-axis measurement
    standard deviation. Magnitudes are retained. One direction leaves rotation
    about that direction unobservable.

    Set max_nis to a finite nonnegative threshold on the three-component
    normalized innovation squared. Above it, return the original state
    unchanged. Equality is accepted. The default disables rejection.
    """
    reference = _vector(world)
    if not reference.any():
        raise ValueError("world reference must be nonzero")
    expected = hamilton.rotate(hamilton.conjugate(state.attitude), reference)
    # Exp(-δθ) v ≈ v + [v]× δθ for a body-frame observation.
    h = np.zeros((3, 6))
    h[:, :3] = hamilton.skew_matrix(expected)
    return _correct(state, _vector(body) - expected, h, std, max_nis)


def observe_attitude(
    state: State,
    measured: hamilton.Quaternion,
    *,
    std: float,
    max_nis: float | None = None,
) -> State:
    """Fuse an independent body-to-world attitude with local per-axis std in radians.

    Set max_nis to a finite nonnegative threshold on the local rotation
    residual's normalized innovation squared. Return the original state
    above the threshold. The default disables rejection.
    """
    residual = hamilton.boxminus(measured, state.attitude, frame="body")
    return _correct(state, np.asarray(residual), np.eye(3, 6), std, max_nis)
