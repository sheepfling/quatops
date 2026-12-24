"""Selectable error-state EKF, CKF and UKF navigation and square-root forms."""

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite, pi
from typing import Literal, Self, get_args

import numpy as np
from numpy.typing import ArrayLike

from quatops.python import hamilton

from . import eskf
from ._filter import components, correct, covariance, vector
from ._sigma import (
    Algorithm,
    Points,
    RootCorrection,
    attitude_mean,
    condition,
    condition_noise,
    points,
    qr_root,
    root,
    split,
    validated_factor,
)
from .aerodynamics import Aerodynamics
from .eskf import MotionModel, Nominal, State
from .measurements import MeasurementModel
from .process_noise import ProcessNoise

__all__ = [
    "PVA",
    "Algorithm",
    "Frame",
    "MotionAlgorithm",
    "RootState",
    "Update",
    "observe",
    "observe_acceleration",
    "observe_attitude",
    "observe_position",
    "observe_velocity",
    "predict",
    "project",
    "update",
]

type MotionAlgorithm = Algorithm | Literal["hybrid"]
type Frame = Literal["world", "body"]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class RootState:
    """Nominal point and lower triangular S with local covariance S Sᵀ."""

    point: Nominal
    factor: np.ndarray

    def __post_init__(self) -> None:
        """Accept finite triangular factors, including singular ones."""
        size = self.point.dimension
        object.__setattr__(self, "factor", validated_factor(self.factor, size))

    @classmethod
    def from_state(cls, state: State) -> Self:
        """Factor a full estimate once at the input boundary."""
        return cls(
            point=state.plus(np.zeros(state.dimension)), factor=root(state.covariance)
        )

    def full(self) -> State:
        """Materialize a full estimate for a covariance consumer."""
        return eskf.with_covariance(self.point, self.factor @ self.factor.T)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class PVA:
    """Position, physical velocity and net acceleration with joint 9×9 covariance."""

    frame: Frame
    position: hamilton.Vector
    velocity: hamilton.Vector
    acceleration: hamilton.Vector
    covariance: np.ndarray


def _point(state: State | RootState) -> Nominal:
    return state.point if isinstance(state, RootState) else state


def _factor(state: State | RootState) -> np.ndarray:
    return state.factor if isinstance(state, RootState) else root(state.covariance)


def _points(state: State | RootState, algorithm: Algorithm) -> Points:
    if algorithm not in get_args(Algorithm.__value__):
        raise ValueError("unknown filter algorithm")
    cloud = points(_factor(state), unscented=algorithm == "ukf")
    if np.any(np.linalg.norm(cloud.offsets[:, 6:9], axis=1) >= pi):
        raise ValueError("sigma points exceed the local attitude chart")
    return cloud


def _mean(samples: list[Nominal], weights: np.ndarray, center: Nominal) -> Nominal:
    q = attitude_mean([s.attitude for s in samples], weights, center.attitude)
    mean = weights @ np.array([s.coordinates(q) for s in samples])
    shift = mean - center.coordinates(q)
    shift[6:9] = hamilton.boxminus(q, center.attitude, frame="body")
    return center.plus(shift)


def predict[T: (State, RootState)](
    state: T,
    *,
    model: MotionModel,
    gyro: ArrayLike,
    dt: float,
    gyro_std: float,
    gyro_walk_std: float,
    accel_walk_std: float,
    process_noise: ProcessNoise | None = None,
    algorithm: MotionAlgorithm = "ekf",
) -> T:
    """Propagate navigation under additive noise evaluated at the nominal point.

    EKF requires TranslationStep. CKF and UKF use the model's nominal outputs
    on the local rotation manifold. Hybrid samples the aerodynamic inputs
    and linearizes gyro propagation. Gyro and walk units follow predict_motion.
    """
    base = _point(state)
    rate = vector(gyro)
    dynamics = eskf.motion_dynamics(
        base,
        translation=model(base, dt),
        gyro=rate,
        dt=dt,
        gyro_std=gyro_std,
        gyro_walk_std=gyro_walk_std,
        accel_walk_std=accel_walk_std,
        process_noise=process_noise,
    )
    mean = dynamics.point
    if algorithm == "ekf":
        phi = dynamics.transition
        if phi is None:
            raise ValueError("EKF prediction requires a translation Jacobian")
        if isinstance(state, State):
            return eskf.with_covariance(
                mean, phi @ state.covariance @ phi.T + dynamics.noise
            )
        columns = phi @ state.factor
    elif algorithm == "hybrid":
        if not isinstance(model, Aerodynamics) or dynamics.transition is None:
            raise TypeError("hybrid prediction requires an aerodynamic model")
        # Davis Algorithm 3. Through RK4 even coefficients and residual
        # acceleration change intermediate velocity. Sample all of them.
        active = (*range(3, 6), *range(15, base.dimension))
        remaining = (*range(3), *range(6, 15))
        block = split(_factor(state), active, remaining)
        cloud = block.cloud
        inputs = [base.plus(d) for d in cloud.offsets]
        steps = model.propagate_many(inputs, dt)
        pv = np.array(
            [np.concatenate([step.position, step.velocity]) for step in steps]
        )
        center = cloud.mean_weights @ pv
        shift = np.zeros(base.dimension)
        shift[:6] = center - np.concatenate([mean.position, mean.velocity])
        mean = mean.plus(shift)
        # Keep the lifted correlations in the attitude, biases and parameters.
        lifted = dynamics.transition @ (cloud.offsets.T * cloud.scales)
        lifted[:6] = cloud.columns(pv, center)
        columns = np.hstack([lifted, dynamics.transition @ block.linear])
    else:
        cloud = _points(state, algorithm)
        samples: list[Nominal] = []
        inputs = [base.plus(delta) for delta in cloud.offsets[: 2 * base.dimension]]
        for point, step in zip(inputs, model.propagate_many(inputs, dt), strict=True):
            rotation = hamilton.from_rotvec((rate - point.gyro_bias) * dt)
            samples.append(eskf.advance(point, step, rotation))
        if algorithm == "ukf":
            samples.append(mean)
        mean = _mean(samples, cloud.mean_weights, mean)
        columns = cloud.columns(
            np.array([s.coordinates(mean.attitude) for s in samples]),
            mean.coordinates(mean.attitude),
        )
    if isinstance(state, RootState):
        return RootState(
            point=mean, factor=qr_root(np.hstack([columns, root(dynamics.noise)]))
        )
    return eskf.with_covariance(mean, columns @ columns.T + dynamics.noise)


def _jacobian(point: Nominal, function: Callable[[Nominal], np.ndarray]) -> np.ndarray:
    # Centered differences in the same local coordinates used for injection.
    steps: np.ndarray = float(np.cbrt(np.finfo(float).eps)) * np.maximum(
        1.0, np.abs(point.coordinates(point.attitude))
    )
    return np.column_stack(
        [
            (function(point.plus(d)) - function(point.plus(-d))) / (2 * h)
            for d, h in zip(np.eye(point.dimension) * steps, steps, strict=True)
        ]
    )


def observe[T: (State, RootState)](
    state: T,
    measured: ArrayLike,
    *,
    expected: Callable[[Nominal], ArrayLike],
    std: float,
    algorithm: Algorithm = "ekf",
    jacobian: np.ndarray | None = None,
    active_axes: tuple[int, ...] | None = None,
    max_nis: float | None = None,
) -> T:
    """Fuse an independent three-vector with isotropic per-axis standard deviation.

    EKF uses an analytic 3×n Jacobian or centered local differences. CKF and
    UKF evaluate expected at each point. For CKF, active_axes lists every
    error coordinate read by expected, in cubature order. Omitted directions
    must be invariant. Reject above the optional NIS gate.
    """
    if (
        not isfinite(std)
        or std <= 0
        or (max_nis is not None and (not isfinite(max_nis) or max_nis < 0))
    ):
        raise ValueError("expected positive finite std and nonnegative finite gate")
    if active_axes is not None and algorithm != "ckf":
        raise ValueError("active_axes requires CKF")
    point = _point(state)

    def evaluate(s: Nominal) -> np.ndarray:
        return vector(expected(s))

    if algorithm == "ekf":
        mean = evaluate(point)
        h = _jacobian(point, evaluate) if jacobian is None else np.asarray(jacobian)
        if (
            h.shape != (3, point.dimension)
            or h.dtype.kind not in "iuf"
            or not np.isfinite(h).all()
        ):
            raise ValueError("invalid observation Jacobian")
        if isinstance(state, State):
            update = correct(
                state.covariance,
                vector(measured) - mean,
                h,
                std,
                max_nis,
                angle=slice(6, 9),
            )
            return (
                state
                if update is None
                else eskf.with_covariance(point.plus(update.delta), update.covariance)
            )
        x = state.factor
        y = h @ x
    else:
        if jacobian is not None:
            raise ValueError("only EKF uses an observation Jacobian")
        moments = _sample(state, algorithm, evaluate, active_axes)
        mean = moments.mean
        x = moments.state_columns
        y = moments.output_columns
    return _condition(state, x, y, vector(measured) - mean, std, max_nis)


def _condition[T: (State, RootState)](
    state: T,
    x: np.ndarray,
    y: np.ndarray,
    residual: np.ndarray,
    std: float,
    max_nis: float | None,
) -> T:
    return _inject(state, condition(x, y, residual, std, max_nis, angle=slice(6, 9)))


def _inject[T: (State, RootState)](state: T, update_root: RootCorrection | None) -> T:
    point = _point(state)
    if update_root is None:
        return state
    delta = update_root.delta
    posterior = update_root.columns
    point = point.plus(delta)
    if isinstance(state, RootState):
        return RootState(point=point, factor=qr_root(posterior))
    return eskf.with_covariance(point, posterior @ posterior.T)


def observe_attitude[T: (State, RootState)](
    state: T, measured: hamilton.Quaternion, *, std: float, max_nis: float | None = None
) -> T:
    """Fuse a Hamilton body-to-world attitude with local angular std in radians."""
    point = _point(state)
    residual = hamilton.boxminus(measured, point.attitude, frame="body")
    return observe(
        state,
        residual,
        expected=lambda s: hamilton.boxminus(s.attitude, point.attitude, frame="body"),
        std=std,
        max_nis=max_nis,
        jacobian=np.eye(3, point.dimension, k=6),
    )


def observe_position[T: (State, RootState)](
    state: T, measured: ArrayLike, *, std: float, max_nis: float | None = None
) -> T:
    """Fuse world position directly through its linear measurement map."""
    return observe(
        state,
        measured,
        expected=lambda s: s.position,
        std=std,
        max_nis=max_nis,
        jacobian=np.eye(3, _point(state).dimension),
    )


def observe_velocity[T: (State, RootState)](
    state: T, measured: ArrayLike, *, std: float, max_nis: float | None = None
) -> T:
    """Fuse world velocity directly through its linear measurement map."""
    return observe(
        state,
        measured,
        expected=lambda s: s.velocity,
        std=std,
        max_nis=max_nis,
        jacobian=np.eye(3, _point(state).dimension, k=3),
    )


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class _Moments:
    mean: np.ndarray
    state_columns: np.ndarray
    output_columns: np.ndarray


def _sample(
    state: State | RootState,
    algorithm: Algorithm,
    evaluate: Callable[[Nominal], np.ndarray],
    active_axes: tuple[int, ...] | None,
) -> _Moments:
    point = _point(state)
    if active_axes is None:
        cloud = _points(state, algorithm)
        invariant = None
    else:
        block = split(_factor(state), active_axes)
        cloud = block.cloud
        invariant = block.invariant
        if np.any(np.linalg.norm(cloud.offsets[:, 6:9], axis=1) >= pi):
            raise ValueError("sigma points exceed the local attitude chart")
    values = np.array([evaluate(point.plus(d)) for d in cloud.offsets])
    mean = cloud.mean_weights @ values
    x = cloud.offsets.T * cloud.scales
    y = cloud.columns(values, mean)
    if invariant is not None:
        x = np.hstack([x, invariant])
        y = np.hstack([y, np.zeros((len(mean), invariant.shape[1]))])
    return _Moments(mean=mean, state_columns=x, output_columns=y)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Update[T: (State, RootState)]:
    """Posterior and prior predictive diagnostics, including on rejection."""

    state: T
    accepted: bool
    innovation: np.ndarray
    innovation_covariance: np.ndarray
    nis: float
    log_likelihood: float


def update[T: (State, RootState)](
    state: T,
    measurement: MeasurementModel,
    *,
    algorithm: Algorithm = "ekf",
    max_nis: float | None = None,
) -> Update[T]:
    """Fuse one independent observation at the current prediction time.

    Linear observations use their exact error map. Nonlinear sensors use
    local linearization or the selected sigma rule. A normalized innovation
    squared above max_nis leaves the original state untouched.
    """
    if algorithm not in get_args(Algorithm.__value__):
        raise ValueError("unknown filter algorithm")
    point = _point(state)
    m = len(measurement.covariance)

    def residual(s: Nominal) -> np.ndarray:
        value = np.asarray(measurement.residual(s))
        if (
            value.shape != (m,)
            or value.dtype.kind not in "iuf"
            or not np.isfinite(value).all()
        ):
            raise ValueError("invalid measurement residual")
        return value.astype(float, copy=False)

    if algorithm == "ekf" or measurement.linear:
        innovation = residual(point).copy()
        h = measurement.jacobian(point)
        if h is None:
            h = -_jacobian(point, residual)
        if (
            h.shape != (m, point.dimension)
            or h.dtype.kind not in "iuf"
            or not np.isfinite(h).all()
        ):
            raise ValueError("invalid observation Jacobian")
        x = _factor(state)
        y = h @ x
    else:
        moments = _sample(state, algorithm, residual, None)
        innovation = moments.mean
        x = moments.state_columns
        # Residual deviations have the opposite sign to predicted observations.
        y = -moments.output_columns
    result = condition_noise(
        x, y, innovation, measurement.noise_factor, max_nis, angle=slice(6, 9)
    )
    factor = result.innovation_factor
    predictive = factor @ factor.T
    innovation.flags.writeable = predictive.flags.writeable = False
    return Update(
        state=_inject(state, result.correction),
        accepted=result.correction is not None,
        innovation=innovation,
        innovation_covariance=predictive,
        nis=result.nis,
        log_likelihood=float(
            -0.5 * (result.nis + m * np.log(2 * pi)) - np.log(np.diag(factor)).sum()
        ),
    )


def _aero_moments(
    state: State | RootState, model: Aerodynamics, frame: Frame
) -> _Moments:
    """Davis paired arrays in local error coordinates, with exact conditional affine terms."""
    if frame not in get_args(Frame.__value__):
        raise ValueError("unknown projection frame")
    base = _point(state)
    active = tuple(range(3, 9 if frame == "body" else 6))
    linear = (*range(3), *range(15, base.dimension))
    block = split(_factor(state), active, linear)
    cloud = block.cloud
    if frame == "body" and np.any(np.linalg.norm(cloud.offsets[:, 6:9], axis=1) >= pi):
        raise ValueError("sigma points exceed the local attitude chart")
    values: list[np.ndarray] = []
    directions: list[np.ndarray] = []
    # Position, residual acceleration and coefficients are affine given
    # velocity and (for body output) attitude. Their maps vary per point.
    for d, scale in zip(cloud.offsets, cloud.scales, strict=True):
        point = base.plus(d)
        load = model.net_load(point)
        r = (
            np.asarray(hamilton.to_rotation_matrix(point.attitude)).T
            if frame == "body"
            else np.eye(3)
        )
        values.append(
            np.concatenate(
                [r @ point.position, r @ point.velocity, r @ load.acceleration]
            )
        )
        effect = np.zeros((9, len(linear)))
        effect[:3] = r @ block.linear[:3]
        if point.residual_acceleration is not None:
            effect[6:] = r @ block.linear[15:18]
        count = len(point.parameters)
        if count:
            effect[6:] += r @ load.coefficient_jacobian @ block.linear[-count:]
        directions.append(scale * effect)
    samples = np.array(values)
    mean = cloud.mean_weights @ samples
    x = np.hstack(
        [
            cloud.offsets.T * cloud.scales,
            *(scale * block.linear for scale in cloud.scales),
            block.invariant,
        ]
    )
    y = np.hstack(
        [
            cloud.columns(samples, mean),
            *directions,
            np.zeros((9, block.invariant.shape[1])),
        ]
    )
    return _Moments(mean=mean, state_columns=x, output_columns=y)


def observe_acceleration[T: (State, RootState)](
    state: T,
    measured: ArrayLike,
    *,
    model: Aerodynamics,
    frame: Frame,
    std: float,
    max_nis: float | None = None,
) -> T:
    """Fuse independent net physical acceleration in m/s² by conditional cubature.

    Supply world or instantaneous body components. Raw specific force and
    samples already used to drive prediction are not independent net acceleration.
    """
    moments = _aero_moments(state, model, frame)
    return _condition(
        state,
        moments.state_columns,
        moments.output_columns[6:],
        vector(measured) - moments.mean[6:],
        std,
        max_nis,
    )


def project(
    state: State | RootState,
    *,
    model: MotionModel,
    frame: Frame,
    algorithm: MotionAlgorithm = "ekf",
) -> PVA:
    """Project into world or instantaneous body axes about the fixed world origin.

    Physical vectors are re-expressed without rotating-coordinate derivatives.
    Covariance includes joint state uncertainty, conditional on fixed controls.
    """
    if frame not in get_args(Frame.__value__):
        raise ValueError("unknown projection frame")

    def values(s: Nominal) -> np.ndarray:
        rows = np.array([s.position, s.velocity, vector(model.acceleration(s))])
        if frame == "body":
            rows = rows @ hamilton.to_rotation_matrix(s.attitude)
        return rows.ravel()

    base = _point(state)
    if algorithm == "ekf":
        mean = values(base)
        h = _jacobian(base, values)
        if isinstance(state, RootState):
            columns = h @ state.factor
            p = columns @ columns.T
        else:
            p = h @ state.covariance @ h.T
    elif algorithm == "hybrid":
        if not isinstance(model, Aerodynamics):
            raise TypeError("hybrid projection requires an aerodynamic model")
        moments = _aero_moments(state, model, frame)
        mean = moments.mean
        p = moments.output_columns @ moments.output_columns.T
    else:
        cloud = _points(state, algorithm)
        samples = np.array([values(base.plus(d)) for d in cloud.offsets])
        mean = cloud.mean_weights @ samples
        columns = cloud.columns(samples, mean)
        p = columns @ columns.T
    return PVA(
        frame=frame,
        position=components(mean[:3]),
        velocity=components(mean[3:6]),
        acceleration=components(mean[6:]),
        covariance=covariance(p, 9),
    )
