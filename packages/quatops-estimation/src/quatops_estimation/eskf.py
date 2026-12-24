"""Fixed-gravity inertial ESKF with local attitude errors (Solà §§5–6).

Hamilton wxyz maps body to world. Position and velocity are in world axes,
specific force, angular rate and both biases in body axes. All units are SI.
"""

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from math import hypot, isfinite
from types import MappingProxyType
from typing import Literal, Self

import numpy as np
from numpy.typing import ArrayLike

from quatops.python import hamilton

from ._filter import Correction, components, correct, covariance, van_loan, vector
from .inference import Partition
from .process_noise import ProcessNoise

__all__ = [
    "AccelerationPrior",
    "MotionDynamics",
    "MotionModel",
    "Nominal",
    "Propagation",
    "SpecificForce",
    "State",
    "Translation",
    "TranslationModel",
    "TranslationStep",
    "advance",
    "motion_dynamics",
    "observe_attitude",
    "observe_position",
    "observe_velocity",
    "predict",
    "predict_motion",
    "with_covariance",
]

type Propagation = Literal["sola", "van_loan"]

_POS = slice(0, 3)
_VEL = slice(3, 6)
_ANGLE = slice(6, 9)
_ACCEL = slice(9, 12)
_GYRO = slice(12, 15)
_SIZE = 15
_RESIDUAL = slice(15, 18)
_TRANSLATION_AXES = np.array(
    [*range(_VEL.stop), *range(_RESIDUAL.start, _RESIDUAL.stop)]
)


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


def _parameters(values: Mapping[str, float]) -> Mapping[str, float]:
    if any(not str.strip(k) or not isfinite(v) for k, v in values.items()):
        raise ValueError("expected named finite motion parameters")
    return MappingProxyType({k: float(v) for k, v in values.items()})


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Nominal:
    """Navigation coordinates without covariance, including model parameters."""

    position: hamilton.Vector
    velocity: hamilton.Vector
    attitude: hamilton.Quaternion
    accel_bias: hamilton.Vector
    gyro_bias: hamilton.Vector
    residual_acceleration: hamilton.Vector | None = None
    parameters: Mapping[str, float] = field(default_factory=dict[str, float])

    def __post_init__(self) -> None:
        """Normalize attitude and snapshot vectors and named parameters."""
        object.__setattr__(self, "position", components(vector(self.position)))
        object.__setattr__(self, "velocity", components(vector(self.velocity)))
        object.__setattr__(self, "attitude", hamilton.normalize(self.attitude))
        object.__setattr__(self, "accel_bias", components(vector(self.accel_bias)))
        object.__setattr__(self, "gyro_bias", components(vector(self.gyro_bias)))
        if self.residual_acceleration is not None:
            object.__setattr__(
                self,
                "residual_acceleration",
                components(vector(self.residual_acceleration)),
            )
        object.__setattr__(self, "parameters", _parameters(self.parameters))

    @property
    def dimension(self) -> int:
        """Number of local error coordinates, including three for attitude."""
        return (_SIZE if self.residual_acceleration is None else _RESIDUAL.stop) + len(
            self.parameters
        )

    def plus(self, delta: np.ndarray) -> "Nominal":
        """Retract a local error into a new nominal point, without uncertainty."""
        if delta.shape != (self.dimension,):
            raise ValueError("wrong error dimension")
        return Nominal(
            position=components(self.position + delta[_POS]),
            velocity=components(self.velocity + delta[_VEL]),
            attitude=hamilton.boxplus(self.attitude, delta[_ANGLE], frame="body"),
            accel_bias=components(self.accel_bias + delta[_ACCEL]),
            gyro_bias=components(self.gyro_bias + delta[_GYRO]),
            residual_acceleration=components(
                self.residual_acceleration + delta[_RESIDUAL]
            )
            if self.residual_acceleration is not None
            else None,
            parameters={
                name: float(value + delta[i])
                for i, (name, value) in enumerate(
                    self.parameters.items(), start=self.dimension - len(self.parameters)
                )
            },
        )

    def coordinates(self, reference: hamilton.Quaternion) -> np.ndarray:
        """Return additive coordinates with attitude local to reference."""
        return np.concatenate(
            [
                self.position,
                self.velocity,
                hamilton.boxminus(self.attitude, reference, frame="body"),
                self.accel_bias,
                self.gyro_bias,
                self.residual_acceleration or (),
                list(self.parameters.values()),
            ]
        )


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class State(Nominal):
    """Inertial estimate with a read-only covariance snapshot.

    Error order is position (m), velocity (m/s), local angle (rad),
    accelerometer bias (m/s²), gyro bias (rad/s), then optional world residual
    acceleration (m/s²), then additive motion parameters in insertion order.
    Construction normalizes the attitude and requires a finite symmetric
    positive semidefinite covariance.
    """

    covariance: np.ndarray

    def __post_init__(self) -> None:
        """Validate the navigation point and snapshot the covariance."""
        Nominal.__post_init__(self)
        object.__setattr__(
            self, "covariance", covariance(self.covariance, self.dimension)
        )

    def with_parameters(self, means: Mapping[str, float], *, prior: np.ndarray) -> Self:
        """Append an independent model prior in the supplied key order.

        For correlated initialization construct State with the full joint covariance.
        """
        if self.parameters or not means:
            raise ValueError("expected new parameters on a state without parameters")
        n = len(self.covariance)
        p = np.zeros((n + len(means), n + len(means)))
        p[:n, :n] = self.covariance
        p[n:, n:] = covariance(prior, len(means))
        return replace(self, parameters=means, covariance=p)

    def without_parameters(self, *, drop_acceleration: bool = False) -> Self:
        """Marginalize model parameters, optionally dropping residual acceleration too."""
        residual = None if drop_acceleration else self.residual_acceleration
        size = _SIZE if residual is None else _RESIDUAL.stop
        if size == len(self.covariance):
            return self
        return replace(
            self,
            parameters={},
            residual_acceleration=residual,
            covariance=self.covariance[:size, :size],
        )

    def with_residual_acceleration(
        self, *, std: float, mean: hamilton.Vector = (0.0, 0.0, 0.0)
    ) -> Self:
        """Append independent world acceleration in m/s² for white jerk driving noise."""
        if self.parameters:
            raise ValueError("initialize residual acceleration before model parameters")
        if self.residual_acceleration is not None:
            raise ValueError("residual acceleration is already present")
        if not isfinite(std) or std < 0:
            raise ValueError("residual acceleration std must be finite and nonnegative")
        p = np.zeros((18, 18))
        p[:_SIZE, :_SIZE] = self.covariance
        p[_RESIDUAL, _RESIDUAL] = np.eye(3) * std**2
        return replace(self, residual_acceleration=mean, covariance=p)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Translation:
    """Predicted world translation, optional propagated acceleration and parameter means.

    Optional additive step noise follows the same output order.
    """

    position: hamilton.Vector
    velocity: hamilton.Vector
    noise: np.ndarray | None = None
    residual_acceleration: hamilton.Vector | None = None
    parameters: Mapping[str, float] = field(default_factory=dict[str, float])

    def __post_init__(self) -> None:
        """Validate the model output before applying it to a covariance."""
        object.__setattr__(self, "position", components(vector(self.position)))
        object.__setattr__(self, "velocity", components(vector(self.velocity)))
        object.__setattr__(self, "parameters", _parameters(self.parameters))
        if self.residual_acceleration is not None:
            object.__setattr__(
                self,
                "residual_acceleration",
                components(vector(self.residual_acceleration)),
            )
        if self.noise is not None:
            object.__setattr__(self, "noise", covariance(self.noise, self.rows))

    @property
    def rows(self) -> int:
        """Number of model output coordinates."""
        return (6 if self.residual_acceleration is None else 9) + len(self.parameters)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class TranslationStep(Translation):
    """Discrete prediction of world position and velocity for one interval.

    Output order is position, velocity, explicitly propagated residual
    acceleration (omit to hold constant), then all named parameters.
    Jacobian columns follow State order. Independent discrete noise
    follows the output order on both axes.
    gyro_jacobian differentiates these outputs against the held rate sample
    for joint translation and attitude noise. Arrays are snapshotted at construction.
    """

    jacobian: np.ndarray
    gyro_jacobian: np.ndarray | None = None

    def __post_init__(self) -> None:
        """Validate the linearization in addition to the model outputs."""
        Translation.__post_init__(self)
        rows = self.rows
        count = len(self.parameters)
        j = np.asarray(self.jacobian)
        if (
            j.shape not in ((rows, _SIZE + count), (rows, _RESIDUAL.stop + count))
            or (
                self.residual_acceleration is not None
                and j.shape[1] != _RESIDUAL.stop + count
            )
            or j.dtype.kind not in "iuf"
            or not np.isfinite(j).all()
        ):
            raise ValueError("invalid translation Jacobian dimensions or values")
        j = j.astype(float, copy=True)
        j.flags.writeable = False
        object.__setattr__(self, "jacobian", j)
        if self.gyro_jacobian is not None:
            g = np.asarray(self.gyro_jacobian)
            if (
                g.shape != (rows, 3)
                or g.dtype.kind not in "iuf"
                or not np.isfinite(g).all()
            ):
                raise ValueError("invalid translation gyro Jacobian")
            g = g.astype(float, copy=True)
            g.flags.writeable = False
            object.__setattr__(self, "gyro_jacobian", g)


class MotionModel(ABC):
    """Translation law independent of covariance storage and filter choice."""

    __slots__ = ()

    @abstractmethod
    def __call__(self, state: Nominal, dt: float) -> Translation:
        """Advance by dt seconds. Return TranslationStep for an analytic Jacobian."""

    def with_gyro(self, gyro: hamilton.Vector) -> Self:
        """Bind a held raw rate sample for models with rotating translation loads."""
        return self

    def prediction_partition(self, state: Nominal) -> Partition | None:
        """Select hybrid sampled axes and remaining constant linear transition axes."""
        return None

    def projection_partition(self, state: Nominal, *, body: bool) -> Partition | None:
        """Declare nonlinear and conditionally affine PVA dependencies."""
        return None

    def acceleration_response(
        self, state: Nominal, directions: np.ndarray
    ) -> np.ndarray:
        """Evaluate exact increments along conditionally affine directions."""
        base = np.asarray(self.acceleration(state))
        return np.column_stack(
            [self.acceleration(state.plus(d)) - base for d in directions.T]
        )

    def propagate_many(self, states: Sequence[Nominal], dt: float) -> list[Translation]:
        """Evaluate ordered sigma points. Optimizations may omit Jacobians and noise."""
        return [self(state, dt) for state in states]

    @abstractmethod
    def acceleration(self, state: Nominal) -> hamilton.Vector:
        """Return instantaneous net world acceleration in m/s² at the state origin."""


type TranslationModel = Callable[[State, float], TranslationStep]


def _add_process_noise(
    p: np.ndarray, model: ProcessNoise, dt: float, state: Nominal
) -> None:
    q = np.asarray(model(dt))
    if q.shape in ((3, 3), (6, 6)):
        p[: len(q), : len(q)] += covariance(q, len(q))
    elif q.shape == (9, 9):
        if state.residual_acceleration is None:
            raise ValueError(
                "9x9 process noise requires state.with_residual_acceleration(std=...)"
            )
        p[_TRANSLATION_AXES[:, None], _TRANSLATION_AXES] += covariance(q, 9)
    else:
        raise ValueError(
            "process noise must be a 3x3, 6x6 or 9x9 translation covariance"
        )


def _linearize_acceleration(
    state: Nominal,
    measured: np.ndarray,
    gravity: np.ndarray,
    jacobian: np.ndarray | None,
) -> np.ndarray:
    """Fill the velocity dynamics rows and return world acceleration."""
    force = measured - state.accel_bias
    rotation = np.asarray(hamilton.to_rotation_matrix(state.attitude))
    if jacobian is not None:
        jacobian[:, _ANGLE] = -rotation @ hamilton.skew_matrix(force)
        jacobian[:, _ACCEL] = -rotation
    acceleration = rotation @ force + gravity
    if state.residual_acceleration is not None:
        if jacobian is not None:
            jacobian[:, _RESIDUAL] = np.eye(3)
        acceleration += state.residual_acceleration
    return acceleration


@dataclass(frozen=True, slots=True, kw_only=True)
class SpecificForce(MotionModel):
    """One held body accelerometer sample, world gravity and per-axis std in m/s².

    Acceleration and measurement noise use the starting body axes. The
    sample drives position and velocity jointly over the whole interval.
    """

    accel: hamilton.Vector
    gravity: hamilton.Vector
    accel_std: float

    def __post_init__(self) -> None:
        """Snapshot the sample and validate its uncertainty."""
        object.__setattr__(self, "accel", components(vector(self.accel)))
        object.__setattr__(self, "gravity", components(vector(self.gravity)))
        if not isfinite(self.accel_std) or self.accel_std < 0:
            raise ValueError("expected finite nonnegative accelerometer std")

    def _evaluate(self, state: Nominal, h: np.ndarray | None) -> np.ndarray:
        if state.parameters:
            raise ValueError(
                "remove model parameters before specific force propagation"
            )
        return _linearize_acceleration(
            state, np.asarray(self.accel), np.asarray(self.gravity), h
        )

    def acceleration(self, state: Nominal) -> hamilton.Vector:
        """Return bias-corrected net world acceleration including gravity."""
        return components(self._evaluate(state, None))

    def __call__(self, state: Nominal, dt: float) -> TranslationStep:
        """Integrate a held acceleration sample with correlated position and velocity noise."""
        if not isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        h = np.zeros((3, state.dimension))
        a = self._evaluate(state, h)
        gain = np.vstack([0.5 * dt**2 * np.eye(3), dt * np.eye(3)])
        j = np.eye(6, state.dimension)
        j[:3, 3:6] = dt * np.eye(3)
        return TranslationStep(
            position=components(
                state.position + dt * (np.asarray(state.velocity) + 0.5 * dt * a)
            ),
            velocity=components(state.velocity + dt * a),
            jacobian=j + gain @ h,
            noise=self.accel_std**2 * (gain @ gain.T),
        )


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
    process_noise: ProcessNoise | None = None,
) -> State:
    """Advance one IMU interval using the starting attitude and velocity.

    Supply body specific force in m/s², body rate in rad/s, known world
    gravity in m/s² and positive elapsed seconds. Sensor standard deviations
    are per sample. Bias random walks are in bias units per square root
    second. All four sources are independent and isotropic. The optional
    SciPy van_loan method integrates the frozen continuous covariance model.

    process_noise(dt) supplies additional independent discrete world-frame
    covariance for position (3×3), position and velocity (6×6), or both
    plus residual acceleration (9×9). A 9×9 model needs an augmented state.
    Omission adds no noise and preserves any existing acceleration state.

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
    if state.parameters:
        raise ValueError(
            "use predict_motion or marginalize model parameters before IMU prediction"
        )
    measured = vector(accel)
    gravity_world = vector(gravity)
    size = len(state.covariance)
    f = np.zeros((size, size))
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
                0.0,
            ],
            3,
        )[:size]
    )
    if method == "sola":
        # Equations 261–269 use first-order translation error and discrete
        # impulses. Only the nominal position has the half-acceleration term.
        phi = np.eye(size) + dt * f
        if state.residual_acceleration is not None:
            # Retain the exact constant-acceleration chain across jerk steps.
            phi[_POS, _RESIDUAL] = 0.5 * dt**2 * f[_VEL, _RESIDUAL]
        phi[_ANGLE, _ANGLE] = np.asarray(hamilton.to_rotation_matrix(step)).T
        p = phi @ state.covariance @ phi.T + dt * intensity
    elif method == "van_loan":
        f[_ANGLE, _ANGLE] = -np.asarray(hamilton.skew_matrix(rate))
        p = van_loan(state.covariance, f, intensity, dt)
    else:
        raise ValueError(f"unknown propagation method: {method!r}")
    if process_noise is not None:
        _add_process_noise(p, process_noise, dt, state)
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
        residual_acceleration=state.residual_acceleration,
        covariance=p,
    )


def predict_motion(
    state: State,
    *,
    model: TranslationModel | MotionModel,
    gyro: ArrayLike,
    dt: float,
    gyro_std: float,
    gyro_walk_std: float,
    accel_walk_std: float,
    process_noise: ProcessNoise | None = None,
) -> State:
    """Predict translation from model(state, dt) and attitude from the gyro.

    The model owns all translation effects including gravity and any
    residual acceleration. Use independent controls. Supply the same body
    rate, per-sample gyro std and bias walk strengths as in predict.
    Optional process_noise adds independent discrete noise after the model.
    The gyro uses a held sample and both bias walks enter at interval end.
    """
    if isinstance(model, MotionModel):
        model = model.with_gyro(components(vector(gyro)))
    dynamics = motion_dynamics(
        state,
        translation=model(state, dt),
        gyro=gyro,
        dt=dt,
        gyro_std=gyro_std,
        gyro_walk_std=gyro_walk_std,
        accel_walk_std=accel_walk_std,
        process_noise=process_noise,
    )
    phi = dynamics.transition
    if phi is None:
        raise ValueError("EKF prediction requires a translation Jacobian")
    return with_covariance(
        dynamics.point, phi @ state.covariance @ phi.T + dynamics.noise
    )


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class MotionDynamics:
    """Propagated nominal point, optional analytic transition and additive step Q."""

    point: Nominal
    transition: np.ndarray | None
    noise: np.ndarray


def advance(
    state: Nominal, translation: Translation, rotation: hamilton.Quaternion
) -> Nominal:
    """Combine a translation prediction and right body rotation increment."""
    if tuple(translation.parameters) != tuple(state.parameters):
        raise ValueError("motion parameter names and order must match the state")
    if (
        translation.residual_acceleration is not None
        and state.residual_acceleration is None
    ):
        raise ValueError("model requires a residual acceleration state")
    return Nominal(
        position=translation.position,
        velocity=translation.velocity,
        parameters=translation.parameters,
        residual_acceleration=translation.residual_acceleration
        if translation.residual_acceleration is not None
        else state.residual_acceleration,
        attitude=hamilton.multiply(state.attitude, rotation),
        accel_bias=state.accel_bias,
        gyro_bias=state.gyro_bias,
    )


def motion_dynamics(
    state: Nominal,
    *,
    translation: Translation,
    gyro: ArrayLike,
    dt: float,
    gyro_std: float,
    gyro_walk_std: float,
    accel_walk_std: float,
    process_noise: ProcessNoise | None = None,
) -> MotionDynamics:
    """Combine the model output with held gyro and bias walk dynamics."""
    if not isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive")
    if not all(
        isfinite(s) and s >= 0 for s in (gyro_std, gyro_walk_std, accel_walk_std)
    ):
        raise ValueError("noise strengths must be finite and nonnegative")
    rotvec = (vector(gyro) - state.gyro_bias) * dt
    size = state.dimension
    step = hamilton.from_rotvec(rotvec)
    point = advance(state, translation, step)
    rate_map = dt * np.asarray(hamilton.so3_right_jacobian(rotvec))
    start = (
        size - len(state.parameters)
        if translation.residual_acceleration is None
        else _SIZE
    )
    rows = [*range(6), *range(start, size)]
    phi = None
    if isinstance(translation, TranslationStep):
        if translation.jacobian.shape[1] != size:
            raise ValueError(
                "translation Jacobian must match the state's error dimension"
            )
        phi = np.eye(size)
        phi[rows] = translation.jacobian
        phi[_ANGLE, _ANGLE] = np.asarray(hamilton.to_rotation_matrix(step)).T
        phi[_ANGLE, _GYRO] = -rate_map
    p = np.zeros((size, size))
    if (
        isinstance(translation, TranslationStep)
        and translation.gyro_jacobian is not None
    ):
        joint = np.zeros((size, 3))
        joint[rows] = translation.gyro_jacobian
        joint[_ANGLE] = rate_map
        p += gyro_std**2 * (joint @ joint.T)
    else:
        p[_ANGLE, _ANGLE] += gyro_std**2 * (rate_map @ rate_map.T)
    p[_ACCEL, _ACCEL] += dt * accel_walk_std**2 * np.eye(3)
    p[_GYRO, _GYRO] += dt * gyro_walk_std**2 * np.eye(3)
    if translation.noise is not None:
        p[np.ix_(rows, rows)] += translation.noise
    if process_noise is not None:
        _add_process_noise(p, process_noise, dt, state)
    return MotionDynamics(point=point, transition=phi, noise=p)


def _observe(
    state: State, residual: np.ndarray, block: slice, std: float, max_nis: float | None
) -> State:
    h = np.zeros((3, len(state.covariance)))
    h[:, block] = np.eye(3)
    update = correct(state.covariance, residual, h, std, max_nis, angle=_ANGLE)
    return state if update is None else _inject(state, update)


def _inject(state: State, update: Correction) -> State:
    return with_covariance(state.plus(update.delta), update.covariance)


def with_covariance(point: Nominal, matrix: np.ndarray) -> State:
    """Attach a full local covariance to a nominal navigation point."""
    return State(
        position=point.position,
        velocity=point.velocity,
        attitude=point.attitude,
        accel_bias=point.accel_bias,
        gyro_bias=point.gyro_bias,
        residual_acceleration=point.residual_acceleration,
        parameters=point.parameters,
        covariance=matrix,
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
