"""Selectable error-state EKF, CKF and UKF navigation and square-root forms."""

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite, pi
from typing import Literal, Self, get_args

import numpy as np
from numpy.typing import ArrayLike

from quatops.python import hamilton

from . import eskf, inference
from ._filter import components, correct, covariance, vector
from ._sigma import (
    Algorithm,
    Points,
    RootCorrection,
    attitude_mean,
    condition,
    points,
    qr_root,
    root,
    split,
    validated_factor,
)
from ._transform import Moments, difference_steps, transform
from .eskf import MotionModel, Nominal, State
from .inference import (
    Estimate,
    EuclideanSpace,
    Partition,
    StateSpace,
    Update,
)
from .inference import Rule as MotionAlgorithm
from .measurements import MeasurementModel
from .process_noise import ProcessNoise

__all__ = [
    "PVA",
    "Algorithm",
    "Frame",
    "MotionAlgorithm",
    "NavigationSpace",
    "RootState",
    "Update",
    "as_estimate",
    "observe",
    "observe_acceleration",
    "observe_attitude",
    "observe_position",
    "observe_velocity",
    "predict",
    "project",
    "update",
]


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
    on the local rotation manifold. Hybrid samples the declared nonlinear inputs
    and linearizes gyro propagation. Gyro and walk units follow predict_motion.
    """
    base = _point(state)
    rate = vector(gyro)
    model = model.with_gyro(components(rate))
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
        partition = model.prediction_partition(base)
        if partition is None or dynamics.transition is None:
            raise TypeError("hybrid prediction requires a partition and transition")
        block = split(_factor(state), partition.nonlinear, partition.linear)
        if block.invariant.shape[1]:
            raise ValueError("navigation prediction must cover every error axis")
        cloud = block.cloud
        space = NavigationSpace()
        inputs = [space.plus(base, d) for d in cloud.offsets]
        steps = model.propagate_many(inputs, dt)
        # Translation owns PV and all augmented rows. Attitude and biases
        # keep the navigation transition, including lifted correlations.
        rows = [*range(6), *range(15, base.dimension)]
        values = np.array(
            [
                eskf.advance(point, step, (1.0, 0.0, 0.0, 0.0)).coordinates(
                    point.attitude
                )[rows]
                for point, step in zip(inputs, steps, strict=True)
            ]
        )
        center = cloud.mean_weights @ values
        shift = np.zeros(base.dimension)
        shift[rows] = center - mean.coordinates(mean.attitude)[rows]
        mean = mean.plus(shift)
        lifted = dynamics.transition @ (cloud.offsets.T * cloud.scales)
        lifted[rows] = cloud.columns(values, center)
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
    steps = difference_steps(point.coordinates(point.attitude))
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


def _sample(
    state: State | RootState,
    algorithm: Algorithm,
    evaluate: Callable[[Nominal], np.ndarray],
    active_axes: tuple[int, ...] | None,
) -> Moments[np.ndarray]:
    partition = Partition(nonlinear=active_axes) if active_axes is not None else None
    return transform(
        as_estimate(state),
        evaluate,
        EuclideanSpace(),
        "hybrid" if partition else algorithm,
        partition,
        None,
    )


class NavigationSpace(StateSpace[Nominal]):
    """Navigation geometry including all model-specific additive coordinates."""

    def difference_steps(self, point: Nominal) -> np.ndarray:
        """Scale position and other additive axes while keeping angle errors local."""
        return difference_steps(point.coordinates(point.attitude))

    def plus(self, point: Nominal, delta: np.ndarray) -> Nominal:
        """Inject a displacement in navigation error order."""
        if np.linalg.norm(delta[6:9]) >= pi:
            raise ValueError("sigma points exceed the local attitude chart")
        return point.plus(delta)

    def minus(self, point: Nominal, reference: Nominal) -> np.ndarray:
        """Express all errors relative to the reference body attitude."""
        return point.coordinates(reference.attitude) - reference.coordinates(
            reference.attitude
        )

    def reset(self, point: Nominal, delta: np.ndarray) -> np.ndarray:
        """Transport all attitude cross-covariances after injection."""
        reset = np.eye(point.dimension)
        reset[6:9, 6:9] = hamilton.so3_right_jacobian(delta[6:9])
        return reset

    def mean(
        self,
        samples: list[Nominal],
        weights: np.ndarray,
        nominal: Callable[[], Nominal],
    ) -> Nominal:
        """Average rotations locally and additive coordinates arithmetically."""
        return _mean(samples, weights, nominal())


def as_estimate(state: State | RootState) -> Estimate[Nominal]:
    """Use a navigation estimate with generic inference or a shared IMM."""
    return Estimate(space=NavigationSpace(), point=_point(state), factor=_factor(state))


def _restore[T: (State, RootState)](original: T, estimate: Estimate[Nominal]) -> T:
    if isinstance(original, RootState):
        return RootState(point=estimate.point, factor=estimate.factor)
    return eskf.with_covariance(estimate.point, estimate.covariance)


def update[T: (State, RootState)](
    state: T,
    measurement: MeasurementModel,
    *,
    algorithm: MotionAlgorithm = "ekf",
    max_nis: float | None = None,
) -> Update[T]:
    """Fuse an independent sensor at prediction time, retaining the input storage form."""
    prior = as_estimate(state)
    result = inference.update(prior, measurement, algorithm=algorithm, max_nis=max_nis)

    posterior = _restore(state, result.state) if result.accepted else state
    return result.with_state(posterior)


def _projection_moments(
    state: State | RootState, model: MotionModel, frame: Frame
) -> Moments[np.ndarray]:
    """Davis paired arrays in local error coordinates, with exact conditional affine terms."""
    if frame not in get_args(Frame.__value__):
        raise ValueError("unknown projection frame")
    base = _point(state)
    partition = model.projection_partition(base, body=frame == "body")
    if partition is None:
        raise TypeError("hybrid projection requires a projection partition")
    if frame == "body" and not set(range(6, 9)).issubset(partition.nonlinear):
        raise ValueError("body projection requires nonlinear attitude axes")
    if not set(range(6)).issubset(partition.nonlinear + partition.linear):
        raise ValueError("PVA projection must include position and velocity")

    def response(
        point: Nominal, reference: np.ndarray, columns: np.ndarray
    ) -> np.ndarray:
        r = (
            np.asarray(hamilton.to_rotation_matrix(point.attitude)).T
            if frame == "body"
            else np.eye(3)
        )
        return np.vstack(
            [
                r @ columns[:3],
                r @ columns[3:6],
                r @ model.acceleration_response(point, columns),
            ]
        )

    return transform(
        as_estimate(state),
        lambda s: _pva(s, model, frame),
        EuclideanSpace(),
        "hybrid",
        partition,
        None,
        response,
    )


def _pva(s: Nominal, model: MotionModel, frame: Frame) -> np.ndarray:
    rows = np.array([s.position, s.velocity, vector(model.acceleration(s))])
    if frame == "body":
        rows = rows @ hamilton.to_rotation_matrix(s.attitude)
    return rows.ravel()


def observe_acceleration[T: (State, RootState)](
    state: T,
    measured: ArrayLike,
    *,
    model: MotionModel,
    frame: Frame,
    std: float,
    max_nis: float | None = None,
) -> T:
    """Fuse independent net physical acceleration in m/s² by conditional cubature.

    Supply world or instantaneous body components. Raw specific force and
    samples already used to drive prediction are not independent net acceleration.
    """
    moments = _projection_moments(state, model, frame)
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
        return _pva(s, model, frame)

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
        moments = _projection_moments(state, model, frame)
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
