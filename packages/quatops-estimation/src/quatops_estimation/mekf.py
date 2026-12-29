"""Six-error attitude MEKF using Solà's local angular error (2017, §§5–6).

Hamilton wxyz maps body to world. The true attitude is q ⊗ Exp(δθ).
Covariance coordinates are [δθ_body (rad), δb_gyro (rad/s)].
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from math import hypot, isfinite, pi, sin
from typing import Literal, Self, get_args

import numpy as np
from numpy.typing import ArrayLike

from quatops.python import hamilton

from ._filter import components, correct, covariance, van_loan, vector
from ._sigma import (
    Algorithm,
    Points,
    attitude_mean,
    condition,
    points,
    qr_root,
    root,
    validated_factor,
)

__all__ = [
    "Algorithm",
    "Propagation",
    "RootState",
    "State",
    "observe_attitude",
    "observe_vector",
    "predict",
]


type Propagation = Literal["sola", "van_loan", "closed_form", "numba"]

_I3 = np.eye(3)
_I3.flags.writeable = False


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
        bias = components(vector(self.bias))
        p = covariance(self.covariance, 6)
        object.__setattr__(self, "attitude", hamilton.normalize(self.attitude))
        object.__setattr__(self, "bias", bias)
        object.__setattr__(self, "covariance", p)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class RootState:
    """Hamilton attitude and gyro bias with a lower triangular 6×6 factor."""

    attitude: hamilton.Quaternion
    bias: hamilton.Vector
    factor: np.ndarray

    def __post_init__(self) -> None:
        """Normalize attitude and snapshot a possibly singular factor."""
        object.__setattr__(self, "attitude", hamilton.normalize(self.attitude))
        object.__setattr__(self, "bias", components(vector(self.bias)))
        object.__setattr__(self, "factor", validated_factor(self.factor, 6))

    @classmethod
    def from_state(cls, state: State) -> Self:
        """Factor the covariance once at initialization."""
        return cls(
            attitude=state.attitude, bias=state.bias, factor=root(state.covariance)
        )

    def full(self) -> State:
        """Materialize the covariance for a full-state consumer."""
        return State(
            attitude=self.attitude,
            bias=self.bias,
            covariance=self.factor @ self.factor.T,
        )


def _cloud(state: State | RootState, algorithm: Algorithm) -> Points:
    if algorithm not in get_args(Algorithm.__value__):
        raise ValueError("unknown filter algorithm")
    factor = state.factor if isinstance(state, RootState) else root(state.covariance)
    cloud = points(factor, unscented=algorithm == "ukf")
    if np.any(np.linalg.norm(cloud.offsets[:, :3], axis=1) >= pi):
        raise ValueError("sigma points exceed the local attitude chart")
    return cloud


def predict[T: (State, RootState)](
    state: T,
    gyro: ArrayLike,
    *,
    dt: float,
    gyro_std: float,
    bias_walk_std: float,
    method: Propagation = "sola",
    algorithm: Algorithm = "ekf",
) -> T:
    """Propagate one held body rate in rad/s over positive dt in seconds.

    Supply per-sample gyro standard deviation (rad/s) and bias random walk
    ((rad/s)/sqrt(s)). Both are isotropic and independent.
    Algorithm selects EKF linearization or manifold CKF/UKF sampling.
    Method selects covariance discretization. The default uses Solà's
    short-step model. For the frozen linearized model, use closed_form with
    NumPy or van_loan with SciPy. The numba option compiles the closed-form
    covariance calculation on first use. It requires Numba and SciPy.
    """
    if not isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive")
    if not all(isfinite(s) and s >= 0 for s in (gyro_std, bias_walk_std)):
        raise ValueError("noise strengths must be finite and nonnegative")
    prior = (
        state.covariance
        if isinstance(state, State) and algorithm == "ekf"
        else np.zeros((6, 6))
    )
    rate = vector(gyro) - state.bias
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
            prior,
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
            prior,
            rate,
            dt=dt,
            gyro_std=gyro_std,
            bias_walk_std=bias_walk_std,
        )
    else:
        raise ValueError(f"unknown propagation method: {method!r}")
    mean = hamilton.multiply(state.attitude, step)
    if algorithm == "ekf":
        if isinstance(state, State):
            return State(attitude=mean, bias=state.bias, covariance=p)
        phi = np.eye(6)
        phi[:3, :3] = np.asarray(hamilton.to_rotation_matrix(step)).T
        phi[:3, 3:] = -dt * (
            _I3
            if method == "sola"
            else np.asarray(hamilton.so3_right_jacobian(rotation))
        )
        columns = phi @ state.factor
    else:
        cloud = _cloud(state, algorithm)
        samples = [
            hamilton.multiply(
                hamilton.boxplus(state.attitude, d[:3], frame="body"),
                hamilton.from_rotvec((rate - d[3:]) * dt),
            )
            for d in cloud.offsets
        ]
        mean = attitude_mean(samples, cloud.mean_weights, mean)
        errors = cloud.offsets.copy()
        errors[:, :3] = [hamilton.boxminus(q, mean, frame="body") for q in samples]
        columns = errors.T * cloud.scales
    if isinstance(state, RootState):
        return RootState(
            attitude=mean,
            bias=state.bias,
            factor=qr_root(np.hstack([columns, root(p)])),
        )
    return State(attitude=mean, bias=state.bias, covariance=columns @ columns.T + p)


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
    f = np.zeros((6, 6))
    f[:3, :3] = -np.asarray(hamilton.skew_matrix(rate))
    f[:3, 3:] = -_I3
    # Convert per-sample rate variance to continuous intensity. Bias walk
    # is already specified per sqrt(second). The noise sources are independent.
    q = np.diag([gyro_std**2 * dt] * 3 + [bias_walk_std**2] * 3)
    return van_loan(prior, f, q, dt)


def _correct[T: (State, RootState)](
    state: T,
    residual: np.ndarray,
    jacobian: np.ndarray,
    std: float,
    max_nis: float | None,
    algorithm: Algorithm,
    expected: np.ndarray | None = None,
) -> T:
    if algorithm == "ekf" and isinstance(state, State):
        result = correct(
            state.covariance, residual, jacobian, std, max_nis, angle=slice(0, 3)
        )
        if result is None:
            return state
        return State(
            attitude=hamilton.boxplus(state.attitude, result.delta[:3], frame="body"),
            bias=components(state.bias + result.delta[3:]),
            covariance=result.covariance,
        )
    if algorithm == "ekf":
        x = state.factor if isinstance(state, RootState) else root(state.covariance)
        y = jacobian @ x
    else:
        cloud = _cloud(state, algorithm)
        x = cloud.offsets.T * cloud.scales
        if expected is None:
            # Direct attitude is linear in the current local chart.
            y = x[:3]
        else:
            samples = np.array(
                [
                    hamilton.rotate(hamilton.from_rotvec(-d[:3]), expected)
                    for d in cloud.offsets
                ]
            )
            mean = cloud.mean_weights @ samples
            residual = residual + expected - mean
            y = cloud.columns(samples, mean)
    update = condition(x, y, residual, std, max_nis, angle=slice(0, 3))
    if update is None:
        return state
    q = hamilton.boxplus(state.attitude, update.delta[:3], frame="body")
    bias = components(state.bias + update.delta[3:])
    if isinstance(state, RootState):
        return RootState(attitude=q, bias=bias, factor=qr_root(update.columns))
    return State(attitude=q, bias=bias, covariance=update.columns @ update.columns.T)


def observe_vector[T: (State, RootState)](
    state: T,
    *,
    world: ArrayLike,
    body: ArrayLike,
    std: float,
    max_nis: float | None = None,
    algorithm: Algorithm = "ekf",
) -> T:
    """Fuse a body measurement of a known nonzero world vector.

    Use the same physical units for both vectors and the per-axis measurement
    standard deviation. Magnitudes are retained. One direction leaves rotation
    about that direction unobservable.

    Set max_nis to a finite nonnegative threshold on the three-component
    normalized innovation squared. Above it, return the original state
    unchanged. Equality is accepted. The default disables rejection.
    """
    reference = vector(world)
    if not reference.any():
        raise ValueError("world reference must be nonzero")
    expected = hamilton.rotate(hamilton.conjugate(state.attitude), reference)
    # Exp(-δθ) v ≈ v + [v]× δθ for a body-frame observation.
    h = np.zeros((3, 6))
    h[:, :3] = hamilton.skew_matrix(expected)
    return _correct(
        state, vector(body) - expected, h, std, max_nis, algorithm, np.asarray(expected)
    )


def observe_attitude[T: (State, RootState)](
    state: T,
    measured: hamilton.Quaternion,
    *,
    std: float,
    max_nis: float | None = None,
    algorithm: Algorithm = "ekf",
) -> T:
    """Fuse an independent body-to-world attitude with local per-axis std in radians.

    Set max_nis to a finite nonnegative threshold on the local rotation
    residual's normalized innovation squared. Return the original state
    above the threshold. The default disables rejection.
    """
    residual = hamilton.boxminus(measured, state.attitude, frame="body")
    return _correct(state, np.asarray(residual), np.eye(3, 6), std, max_nis, algorithm)
