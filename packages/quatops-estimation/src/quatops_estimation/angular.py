"""Joint EKF prediction with latent body rates and independent gyro observations."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from math import isfinite
from typing import ClassVar

import numpy as np

from quatops.python import hamilton

from . import eskf
from ._filter import components, covariance, gaussian_log_likelihood, vector
from .inference import Update
from .measurements import MeasurementModel
from .process_noise import ProcessNoise, WhiteNoise

__all__ = [
    "AngularModel",
    "BodyRate",
    "ConstantAngularAcceleration",
    "ConstantRate",
    "GyroUpdate",
    "RigidBody",
]

_RATE = ("omega_x", "omega_y", "omega_z")
_ACCEL = ("alpha_x", "alpha_y", "alpha_z")


def _axes(point: eskf.Nominal, names: tuple[str, ...]) -> list[int]:
    layout = tuple(point.parameters)
    if not set(names).issubset(layout):
        raise ValueError("initialize angular states before prediction or observation")
    return [point.dimension - len(layout) + layout.index(key) for key in names]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class BodyRate(MeasurementModel):
    """Raw body gyro in rad/s measuring latent angular rate plus gyro bias."""

    dimension: ClassVar[int] = 3
    gyro: hamilton.Vector

    def __post_init__(self) -> None:
        """Snapshot the reading and independent measurement covariance."""
        MeasurementModel.__post_init__(self)
        object.__setattr__(self, "gyro", components(vector(self.gyro)))

    @property
    def linear(self) -> bool:
        """The sensor is affine in rate and bias."""
        return True

    def residual(self, point: eskf.Nominal) -> np.ndarray:
        """Return measured minus predicted gyro."""
        _axes(point, _RATE)
        return np.subtract(self.gyro, point.gyro_bias) - [
            point.parameters[k] for k in _RATE
        ]

    def jacobian(self, point: eskf.Nominal) -> np.ndarray:
        """Map rate and bias errors into sensor coordinates."""
        h = np.eye(3, point.dimension, k=12)
        h[:, _axes(point, _RATE)] = np.eye(3)
        return h


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class GyroUpdate:
    """Endpoint posterior, pre-tracker mean body rate (rad/s) and increment NIS."""

    state: eskf.State
    mean_rate: hamilton.Vector
    nis: float


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class _Step:
    point: eskf.Nominal
    transition: np.ndarray
    noise: np.ndarray
    lift: np.ndarray
    driving: np.ndarray
    held: np.ndarray
    derivative: np.ndarray


@dataclass(frozen=True, slots=True, kw_only=True)
class AngularModel(ABC):
    """Body-axis dynamics with short-step integrated white driving noise.

    Supply isotropic angular acceleration density in rad²/s³ or, for an
    acceleration state, angular jerk density in rad²/s⁵. Implement acceleration
    and its local state derivative at the supplied rate. Other parameters are held.
    """

    spectral_density: float
    estimates_acceleration: ClassVar[bool] = False

    def __post_init__(self) -> None:
        """Require a finite nonnegative spectral density."""
        if not isfinite(self.spectral_density) or self.spectral_density < 0:
            raise ValueError("invalid angular spectral density")

    def initialize(
        self,
        state: eskf.State,
        *,
        rate: hamilton.Vector,
        prior: np.ndarray,
        acceleration: hamilton.Vector | None = None,
    ) -> eskf.State:
        """Append independent body rate and optional acceleration in SI units.

        Order the prior by rate xyz then acceleration xyz. Existing translation
        parameters and their correlations are preserved.
        """
        if self.estimates_acceleration != (acceleration is not None):
            raise ValueError("acceleration prior must match the angular model")
        if state.parameters.keys() & (*_RATE, *_ACCEL):
            raise ValueError("angular parameters already present")
        params = dict(state.parameters)
        params.update(zip(_RATE, components(vector(rate)), strict=True))
        if acceleration is not None:
            params.update(zip(_ACCEL, components(vector(acceleration)), strict=True))
        n = state.dimension
        size = n + len(params) - len(state.parameters)
        p = np.zeros((size, size))
        p[:n, :n] = state.covariance
        p[n:, n:] = covariance(prior, size - n)
        return replace(state, parameters=params, covariance=p)

    @abstractmethod
    def acceleration(self, rate: np.ndarray, point: eskf.Nominal) -> np.ndarray:
        """Evaluate angular acceleration in rad/s² at a trial body rate."""

    @abstractmethod
    def jacobian(self, rate: np.ndarray, point: eskf.Nominal) -> np.ndarray:
        """Differentiate acceleration with respect to the complete local state.

        Use the supplied trial rate in place of the state's omega coordinates.
        """

    def predict(
        self,
        state: eskf.State,
        *,
        model: eskf.MotionModel,
        dt: float,
        gyro_walk_std: float,
        accel_walk_std: float,
        process_noise: ProcessNoise | None = None,
    ) -> eskf.State:
        """Advance the joint EKF using explicit midpoint rate and a held rotation.

        Use short steps for changing torque. Noise uses a local integrator
        chain mapped through the held rate sensitivity. Apply BodyRate once
        per independent gyro reading, skipping it during gyro outages.
        """
        step = self._step(
            state,
            model=model,
            dt=dt,
            gyro_walk_std=gyro_walk_std,
            accel_walk_std=accel_walk_std,
            process_noise=process_noise,
        )
        p = (
            step.transition @ state.covariance @ step.transition.T
            + step.noise
            + step.lift @ step.driving @ step.lift.T
        )
        return eskf.with_covariance(step.point, p)

    def predict_increment(
        self,
        state: eskf.State,
        *,
        model: eskf.MotionModel,
        dt: float,
        delta_angle: hamilton.Vector,
        gyro_noise: np.ndarray,
        accel_walk_std: float = 0.0,
        process_noise: ProcessNoise | None = None,
    ) -> GyroUpdate:
        """Predict and condition on one integrated gyro reading in body radians.

        Supply the 6×6 joint covariance of measured angle noise (rad) and
        gyro bias increment (rad/s), including any shared sensor innovations.
        The reading integrates the initial bias and midpoint angular rate.
        Its process noise is shared with attitude and endpoint rate. Do
        not also apply BodyRate or use this increment as a gyro control.
        """
        return self.increment_diagnostics(
            state,
            model=model,
            dt=dt,
            delta_angle=delta_angle,
            gyro_noise=gyro_noise,
            accel_walk_std=accel_walk_std,
            process_noise=process_noise,
        ).state

    def increment_diagnostics(
        self,
        state: eskf.State,
        *,
        model: eskf.MotionModel,
        dt: float,
        delta_angle: hamilton.Vector,
        gyro_noise: np.ndarray,
        accel_walk_std: float = 0.0,
        process_noise: ProcessNoise | None = None,
    ) -> Update[GyroUpdate]:
        """Perform predict_increment and also return its prior innovation and log density.

        Use this in place of predict_increment when comparing model evidence.
        The innovation and covariance are in body radians and radians squared.
        """
        sensor = covariance(gyro_noise, 6)
        step = self._step(
            state,
            model=model,
            dt=dt,
            gyro_walk_std=0.0,
            accel_walk_std=accel_walk_std,
            process_noise=process_noise,
        )
        n = state.dimension
        # Innovation depends on prior rate and bias, the integrated angular
        # disturbance, and measured angle noise. All three are independent.
        h = dt * (step.derivative + np.eye(3, n, k=12))
        residual = vector(delta_angle) - dt * (step.held + state.gyro_bias)
        hp = h @ state.covariance
        q = step.driving
        innovation = hp @ h.T + q[:3, :3] + sensor[:3, :3]
        factor = np.linalg.cholesky(innovation)
        whitened = np.linalg.solve(factor, residual)
        bias = np.eye(n, 3, k=-12)
        cross = step.transition @ hp.T + step.lift @ q[:, :3] + bias @ sensor[3:, :3]
        gain = np.linalg.solve(innovation, cross.T).T
        delta = gain @ residual
        mean_cross = step.derivative @ hp.T + q[:3, :3] / dt
        mean = step.held + mean_cross @ np.linalg.solve(innovation, residual)
        # Joseph form for the three independent sources, followed by
        # transport to the posterior body chart.
        f = step.transition - gain @ h
        lift = step.lift.copy()
        lift[:, :3] -= gain
        g = np.hstack((-gain, bias))
        p = (
            f @ state.covariance @ f.T
            + step.noise
            + lift @ q @ lift.T
            + g @ sensor @ g.T
        )
        reset = np.eye(n)
        reset[6:9, 6:9] = hamilton.so3_right_jacobian(delta[6:9])
        transported = reset @ p @ reset.T
        result = GyroUpdate(
            state=eskf.with_covariance(
                step.point.plus(delta), 0.5 * (transported + transported.T)
            ),
            mean_rate=components(mean),
            nis=float(whitened @ whitened),
        )

        residual.flags.writeable = innovation.flags.writeable = False
        return Update(
            state=result,
            accepted=True,
            innovation=residual,
            innovation_covariance=innovation,
            nis=result.nis,
            log_likelihood=gaussian_log_likelihood(result.nis, factor),
        )

    def _step(
        self,
        state: eskf.State,
        *,
        model: eskf.MotionModel,
        dt: float,
        gyro_walk_std: float,
        accel_walk_std: float,
        process_noise: ProcessNoise | None,
    ) -> _Step:
        q = WhiteNoise(
            driver="CWCJ" if self.estimates_acceleration else "CWCA",
            spectral_density=self.spectral_density,
        )(dt)
        axes = _axes(state, _RATE)
        extra = _axes(state, _ACCEL) if self.estimates_acceleration else []
        if not extra and state.parameters.keys() & _ACCEL:
            raise ValueError("unexpected acceleration states")
        omega = np.array([state.parameters[k] for k in _RATE])
        n = state.dimension
        identity = np.eye(n)[axes]
        held = omega + 0.5 * dt * self.acceleration(omega, state)
        derivative = identity + 0.5 * dt * self.jacobian(omega, state)
        end = omega + dt * self.acceleration(held, state)
        jac = self.jacobian(held, state)
        end_derivative = identity + dt * (jac + jac[:, axes] @ (derivative - identity))
        raw = components(held + state.gyro_bias)
        translation = model.with_gyro(raw)(state, dt)
        step = eskf.motion_dynamics(
            state,
            translation=translation,
            gyro=raw,
            dt=dt,
            gyro_std=0.0,
            gyro_walk_std=gyro_walk_std,
            accel_walk_std=accel_walk_std,
            process_noise=process_noise,
        )
        if step.transition is None or step.gyro_jacobian is None:
            raise ValueError("angular EKF requires analytic translation derivatives")
        response = step.gyro_jacobian
        # The synthetic raw input includes bias, canceling the usual subtraction.
        f = step.transition + response @ (derivative + np.eye(3, n, k=12))
        f[axes] = end_derivative
        lift = np.zeros((n, len(q)))
        lift[:, :3] = response / dt
        lift[axes + extra, 3:] = np.eye(len(q) - 3)
        params = dict(step.point.parameters)
        params.update(zip(_RATE, components(end), strict=True))
        return _Step(
            point=replace(step.point, parameters=params),
            transition=f,
            noise=step.noise,
            lift=lift,
            driving=q,
            held=held,
            derivative=derivative,
        )


class ConstantRate(AngularModel):
    """Hold body angular velocity between disturbances."""

    __slots__ = ()

    def acceleration(self, rate: np.ndarray, point: eskf.Nominal) -> np.ndarray:
        """Return zero deterministic acceleration."""
        return np.zeros(3)

    def jacobian(self, rate: np.ndarray, point: eskf.Nominal) -> np.ndarray:
        """The rate drift is independent of state."""
        return np.zeros((3, point.dimension))


class ConstantAngularAcceleration(AngularModel):
    """Estimate body acceleration driven by white angular jerk."""

    __slots__ = ()
    estimates_acceleration = True

    def acceleration(self, rate: np.ndarray, point: eskf.Nominal) -> np.ndarray:
        """Read the three held acceleration coordinates."""
        return np.array([point.parameters[k] for k in _ACCEL])

    def jacobian(self, rate: np.ndarray, point: eskf.Nominal) -> np.ndarray:
        """Select the acceleration error coordinates."""
        j = np.zeros((3, point.dimension))
        j[:, _axes(point, _ACCEL)] = np.eye(3)
        return j


@dataclass(frozen=True, slots=True, kw_only=True)
class RigidBody(AngularModel):
    """Euler dynamics with principal inertias in kg m² and held body torque in N m."""

    inertia: hamilton.Vector
    torque: hamilton.Vector = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        """Require physical principal moments and finite torque."""
        AngularModel.__post_init__(self)
        inertia = components(vector(self.inertia))
        if min(inertia) <= 0 or 2 * max(inertia) > sum(inertia):
            raise ValueError("invalid principal moments of inertia")
        object.__setattr__(self, "inertia", inertia)
        object.__setattr__(self, "torque", components(vector(self.torque)))

    def acceleration(self, rate: np.ndarray, point: eskf.Nominal) -> np.ndarray:
        """Include gyroscopic coupling in principal body axes."""
        return (self.torque - np.cross(rate, rate * self.inertia)) / self.inertia

    def jacobian(self, rate: np.ndarray, point: eskf.Nominal) -> np.ndarray:
        """Differentiate Euler's gyroscopic term at the trial rate."""
        j = np.zeros((3, point.dimension))
        momentum = np.asarray(hamilton.skew_matrix(rate * self.inertia))
        j[:, _axes(point, _RATE)] = (
            momentum - np.asarray(hamilton.skew_matrix(rate)) * self.inertia
        ) / np.asarray(self.inertia)[:, None]
        return j
