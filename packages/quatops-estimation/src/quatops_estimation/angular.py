"""Joint EKF prediction with latent body rates and independent gyro observations."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from math import isfinite
from typing import ClassVar

import numpy as np

from quatops.python import hamilton

from . import eskf
from ._filter import components, covariance, vector
from .measurements import MeasurementModel
from .process_noise import ProcessNoise, WhiteNoise

__all__ = [
    "AngularModel",
    "BodyRate",
    "ConstantAngularAcceleration",
    "ConstantRate",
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
        p = f @ state.covariance @ f.T + step.noise + lift @ q @ lift.T
        return eskf.with_covariance(replace(step.point, parameters=params), p)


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
