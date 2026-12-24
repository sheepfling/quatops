"""Fixed-gravity inertial ESKF with local attitude errors (Solà §§5–6).

Hamilton wxyz maps body to world. Position and velocity are in world axes,
specific force, angular rate and both biases in body axes. All units are SI.
"""

from dataclasses import dataclass
from math import hypot, isfinite
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from quatops.python import hamilton

from ._filter import Correction, components, correct, covariance, van_loan, vector

__all__ = [
    "AccelerationPrior",
    "Propagation",
    "State",
    "observe_attitude",
    "observe_position",
    "observe_velocity",
    "predict",
]

type Propagation = Literal["sola", "van_loan"]

_POS = slice(0, 3)
_VEL = slice(3, 6)
_ANGLE = slice(6, 9)
_ACCEL = slice(9, 12)
_GYRO = slice(12, 15)
_SIZE = 15


@dataclass(frozen=True, slots=True, kw_only=True)
class AccelerationPrior:
    """Independent world acceleration at interval start, with optional known jerk.

    Supply net acceleration (m/s²), a per-axis standard deviation (m/s²)
    independent across intervals, and deterministic constant jerk (m/s³).
    With max_nis set, an inconsistent prior falls back to IMU-only prediction.
    """

    acceleration: hamilton.Vector
    std: float
    jerk: hamilton.Vector = (0.0, 0.0, 0.0)
    max_nis: float | None = None

    def __post_init__(self) -> None:
        """Snapshot the world vectors and validate the uncertainty and gate."""
        object.__setattr__(self, "acceleration", components(vector(self.acceleration)))
        object.__setattr__(self, "jerk", components(vector(self.jerk)))
        if not isfinite(self.std) or self.std < 0:
            raise ValueError("prior std must be finite and nonnegative")
        if self.max_nis is not None and (
            not isfinite(self.max_nis) or self.max_nis < 0
        ):
            raise ValueError("max_nis must be finite and nonnegative")


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class State:
    """Inertial estimate with a read-only 15×15 covariance snapshot.

    Error order is position (m), velocity (m/s), local angle (rad),
    accelerometer bias (m/s²), gyro bias (rad/s). Construction normalizes
    the attitude and requires a finite symmetric positive semidefinite covariance.
    """

    position: hamilton.Vector
    velocity: hamilton.Vector
    attitude: hamilton.Quaternion
    accel_bias: hamilton.Vector
    gyro_bias: hamilton.Vector
    covariance: np.ndarray

    def __post_init__(self) -> None:
        """Snapshot vectors and validate the nominal state and error covariance."""
        object.__setattr__(self, "position", components(vector(self.position)))
        object.__setattr__(self, "velocity", components(vector(self.velocity)))
        object.__setattr__(self, "attitude", hamilton.normalize(self.attitude))
        object.__setattr__(self, "accel_bias", components(vector(self.accel_bias)))
        object.__setattr__(self, "gyro_bias", components(vector(self.gyro_bias)))
        object.__setattr__(self, "covariance", covariance(self.covariance, _SIZE))


def _linearize_acceleration(
    state: State, measured: np.ndarray, gravity: np.ndarray, jacobian: np.ndarray
) -> np.ndarray:
    """Fill the velocity dynamics rows and return world acceleration."""
    force = measured - state.accel_bias
    rotation = np.asarray(hamilton.to_rotation_matrix(state.attitude))
    jacobian[:, _ANGLE] = -rotation @ hamilton.skew_matrix(force)
    jacobian[:, _ACCEL] = -rotation
    return rotation @ force + gravity


def predict(
    state: State,
    *,
    accel: ArrayLike,
    gyro: ArrayLike,
    gravity: ArrayLike,
    dt: float,
    accel_std: float,
    gyro_std: float,
    accel_walk_std: float,
    gyro_walk_std: float,
    method: Propagation = "sola",
    prior: AccelerationPrior | None = None,
) -> State:
    """Advance one IMU interval using the starting attitude and velocity.

    Supply body specific force in m/s², body rate in rad/s, known world
    gravity in m/s² and positive elapsed seconds. Sensor standard deviations
    are per sample. Bias random walks are in bias units per square root
    second. All four sources are independent and isotropic. The optional
    SciPy van_loan method integrates the frozen continuous covariance model.

    With an independent acceleration prior, accel must represent the interval
    mean in starting body axes. At least one acceleration uncertainty must
    be positive. Never derive the prior from this IMU or the filter estimate.
    """
    if not isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive")
    if not all(
        isfinite(v) and v >= 0
        for v in (accel_std, gyro_std, accel_walk_std, gyro_walk_std)
    ):
        raise ValueError("noise strengths must be finite and nonnegative")
    measured = vector(accel)
    gravity_world = vector(gravity)
    f = np.zeros((_SIZE, _SIZE))
    f[_POS, _VEL] = np.eye(3)
    acceleration = _linearize_acceleration(state, measured, gravity_world, f[_VEL])
    if prior is not None:
        # The difference observes local attitude and accelerometer bias.
        # Its noise is uncorrelated with the inverse-variance weighted mean.
        scale = hypot(prior.std, accel_std)
        if scale == 0:
            raise ValueError("prior std and accel_std cannot both be zero")
        target = prior.acceleration + 0.5 * dt * np.asarray(prior.jerk)
        update = correct(
            state.covariance,
            target - acceleration,
            f[_VEL],
            scale,
            prior.max_nis,
            angle=_ANGLE,
        )
        if update is None:
            prior = None
        else:
            state = _inject(state, update)
            imu_weight = (prior.std / scale) ** 2
            corrected = _linearize_acceleration(state, measured, gravity_world, f[_VEL])
            acceleration = imu_weight * corrected + (accel_std / scale) ** 2 * target
            accel_std *= prior.std / scale
            f[_VEL] *= imu_weight
    rate = vector(gyro) - state.gyro_bias
    step = hamilton.from_rotvec(rate * dt)
    f[_ANGLE, _GYRO] = -np.eye(3)
    intensity = np.diag(
        np.repeat(
            [
                0.0,
                accel_std**2 * dt,
                gyro_std**2 * dt,
                accel_walk_std**2,
                gyro_walk_std**2,
            ],
            3,
        )
    )
    if method == "sola":
        # Equations 261–269 use first-order translation error and discrete
        # impulses. Only the nominal position has the half-acceleration term.
        phi = np.eye(_SIZE) + dt * f
        phi[_ANGLE, _ANGLE] = np.asarray(hamilton.to_rotation_matrix(step)).T
        p = phi @ state.covariance @ phi.T + dt * intensity
    elif method == "van_loan":
        f[_ANGLE, _ANGLE] = -np.asarray(hamilton.skew_matrix(rate))
        p = van_loan(state.covariance, f, intensity, dt)
    else:
        raise ValueError(f"unknown propagation method: {method!r}")
    velocity = np.asarray(state.velocity)
    position = state.position + dt * (velocity + 0.5 * acceleration * dt)
    if prior is not None:
        # For a linear ramp the interval mean is at dt/2, while the
        # position integral weights acceleration at dt/3.
        position -= np.asarray(prior.jerk) * (dt**3 / 12)
    return State(
        position=components(position),
        velocity=components(velocity + acceleration * dt),
        attitude=hamilton.multiply(state.attitude, step),
        accel_bias=state.accel_bias,
        gyro_bias=state.gyro_bias,
        covariance=p,
    )


def _observe(
    state: State, residual: np.ndarray, block: slice, std: float, max_nis: float | None
) -> State:
    h = np.zeros((3, _SIZE))
    h[:, block] = np.eye(3)
    update = correct(state.covariance, residual, h, std, max_nis, angle=_ANGLE)
    return state if update is None else _inject(state, update)


def _inject(state: State, update: Correction) -> State:
    delta = update.delta
    return State(
        position=components(state.position + delta[_POS]),
        velocity=components(state.velocity + delta[_VEL]),
        attitude=hamilton.boxplus(state.attitude, delta[_ANGLE], frame="body"),
        accel_bias=components(state.accel_bias + delta[_ACCEL]),
        gyro_bias=components(state.gyro_bias + delta[_GYRO]),
        covariance=update.covariance,
    )


def observe_position(
    state: State, measured: ArrayLike, *, std: float, max_nis: float | None = None
) -> State:
    """Fuse world position at the IMU origin with per-axis std in meters.

    Return the original state if the optional NIS threshold is exceeded.
    """
    return _observe(state, vector(measured) - state.position, _POS, std, max_nis)


def observe_velocity(
    state: State, measured: ArrayLike, *, std: float, max_nis: float | None = None
) -> State:
    """Fuse world velocity at the IMU origin with per-axis std in m/s.

    Return the original state if the optional NIS threshold is exceeded.
    """
    return _observe(state, vector(measured) - state.velocity, _VEL, std, max_nis)


def observe_attitude(
    state: State,
    measured: hamilton.Quaternion,
    *,
    std: float,
    max_nis: float | None = None,
) -> State:
    """Fuse body-to-world attitude with local per-axis std in radians.

    Return the original state if the optional NIS threshold is exceeded.
    """
    residual = hamilton.boxminus(measured, state.attitude, frame="body")
    return _observe(state, np.asarray(residual), _ANGLE, std, max_nis)
