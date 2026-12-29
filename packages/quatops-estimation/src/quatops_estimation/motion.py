"""Discrete world-frame translation models for eskf.predict_motion."""

from dataclasses import dataclass
from math import cos, hypot, isfinite, log1p, pi, sin, tan

import numpy as np

from quatops.python import hamilton

from ._chain import free_flow
from ._filter import components, covariance, vector
from .chains import transition
from .eskf import MotionModel, Nominal, State, TranslationStep

__all__ = [
    "ConstantJerk",
    "FreeChain",
    "KinematicBicycle",
    "QuadraticDrag",
    "free_chain",
]


def _check_plain_step(state: Nominal, dt: float) -> None:
    if state.parameters:
        raise ValueError("marginalize motion parameters before switching to this model")
    if not isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive")


def free_chain(state: Nominal, dt: float) -> TranslationStep:
    """Coast at constant velocity or retain the state's net world acceleration.

    Use with predict_motion and independent process_noise. In this model
    residual_acceleration is the entire acceleration, including gravity.
    """
    _check_plain_step(state, dt)
    acceleration = state.residual_acceleration
    phi = np.kron(free_flow(2 if acceleration is None else 3, dt), np.eye(3))
    jacobian = np.zeros((6, state.dimension))
    jacobian[:, :6] = phi[:6, :6]
    mean = phi[:6, :6] @ np.concatenate([state.position, state.velocity])
    if acceleration is not None:
        jacobian[:, 15:18] = phi[:6, 6:]
        mean += phi[:6, 6:] @ acceleration
    return TranslationStep(
        position=components(mean[:3]), velocity=components(mean[3:]), jacobian=jacobian
    )


class FreeChain(MotionModel):
    """Coast or retain net world acceleration, according to the state layout."""

    __slots__ = ()

    def __call__(self, state: Nominal, dt: float) -> TranslationStep:
        """Advance the PV or PVA chain."""
        return free_chain(state, dt)

    def acceleration(self, state: Nominal) -> hamilton.Vector:
        """Return zero for coasting or the retained net acceleration."""
        if state.parameters:
            raise ValueError("free chain does not have model parameters")
        return state.residual_acceleration or (0.0, 0.0, 0.0)


_JERK = ("jerk_x", "jerk_y", "jerk_z")


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ConstantJerk(MotionModel):
    """World PVAJ model with optional continuous white snap (m²/s⁷).

    Start from a state carrying net acceleration. The three jerk parameters
    follow acceleration in the error state. Leave process_noise unset for
    pure white snap.
    """

    snap_density: float | np.ndarray = 0.0

    def __post_init__(self) -> None:
        """Snapshot a scalar or three-axis snap spectral density."""
        if isinstance(self.snap_density, np.ndarray):
            object.__setattr__(self, "snap_density", covariance(self.snap_density, 3))
        elif not isfinite(self.snap_density) or self.snap_density < 0:
            raise ValueError("snap density must be finite and nonnegative")

    def initialize(
        self,
        state: State,
        *,
        prior: np.ndarray,
        mean: hamilton.Vector = (0.0, 0.0, 0.0),
    ) -> State:
        """Append world jerk in m/s³ with an independent 3×3 prior."""
        if state.residual_acceleration is None:
            raise ValueError("initialize net acceleration before jerk")
        return state.with_parameters(
            dict(zip(_JERK, components(vector(mean)), strict=True)), prior=prior
        )

    def acceleration(self, state: Nominal) -> hamilton.Vector:
        """Return the acceleration at this instant before applying jerk."""
        if state.residual_acceleration is None or tuple(state.parameters) != _JERK:
            raise ValueError("initialize the acceleration and jerk states first")
        return state.residual_acceleration

    def __call__(self, state: Nominal, dt: float) -> TranslationStep:
        """Advance position, velocity, acceleration and jerk jointly."""
        if state.residual_acceleration is None or tuple(state.parameters) != _JERK:
            raise ValueError("initialize the acceleration and jerk states first")
        if not isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        step = transition("PVAJ", dt, spectral_density=self.snap_density)
        mean = step.phi @ np.concatenate(
            [
                state.position,
                state.velocity,
                state.residual_acceleration,
                list(state.parameters.values()),
            ]
        )
        jacobian = np.zeros((12, state.dimension))
        jacobian[:, :6] = step.phi[:, :6]
        jacobian[:, 15:] = step.phi[:, 6:]
        return TranslationStep(
            position=components(mean[:3]),
            velocity=components(mean[3:6]),
            residual_acceleration=components(mean[6:9]),
            parameters=state.parameters,
            jacobian=jacobian,
            noise=step.noise,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class QuadraticDrag(MotionModel):
    """Point mass in constant world wind with quadratic drag.

    coefficient is drag area times air density divided by twice the mass
    (1/m). wind is in m/s. Supply non-drag acceleration, including gravity,
    in world m/s². The zero default describes balanced external forces.
    """

    coefficient: float
    wind: hamilton.Vector = (0.0, 0.0, 0.0)
    external_acceleration: hamilton.Vector = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        """Validate the drag coefficient and snapshot world vectors."""
        if not isfinite(self.coefficient) or self.coefficient < 0:
            raise ValueError("drag coefficient must be finite and nonnegative")
        object.__setattr__(self, "wind", components(vector(self.wind)))
        object.__setattr__(
            self,
            "external_acceleration",
            components(vector(self.external_acceleration)),
        )

    def acceleration(self, state: Nominal) -> hamilton.Vector:
        """Combine air drag, external acceleration and any residual."""
        u = np.subtract(state.velocity, self.wind)
        return components(
            self.external_acceleration
            - self.coefficient * hypot(*u) * u
            + (state.residual_acceleration or (0.0, 0.0, 0.0))
        )

    def __call__(self, state: Nominal, dt: float) -> TranslationStep:
        """Apply half the external impulse on each side of the exact drag flow."""
        _check_plain_step(state, dt)
        a = np.asarray(self.external_acceleration)
        if state.residual_acceleration is not None:
            a = a + state.residual_acceleration
        half = 0.5 * dt * a
        wind = np.asarray(self.wind)
        relative = state.velocity + half - wind
        speed = hypot(*relative)
        u = self.coefficient * speed * dt
        gain = 1.0 / (1.0 + u)
        distance_gain = log1p(u) / u if u else 1.0
        # Radial and tangential derivatives differ along the relative wind.
        axis = relative / speed if speed else relative
        radial = np.outer(axis, axis)
        eye = np.eye(3)
        dp = dt * (distance_gain * eye + (gain - distance_gain) * radial)
        dv = gain * eye + (gain**2 - gain) * radial
        jacobian = np.eye(6, state.dimension)
        jacobian[:3, 3:6] = dp
        jacobian[3:, 3:6] = dv
        if state.residual_acceleration is not None:
            jacobian[:3, 15:] = 0.5 * dt * dp
            jacobian[3:, 15:] = 0.5 * dt * (dv + eye)
        return TranslationStep(
            position=components(
                state.position + dt * (wind + distance_gain * relative)
            ),
            velocity=components(wind + gain * relative + half),
            jacobian=jacobian,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class KinematicBicycle(MotionModel):
    """Planar rear-axle motion from wheel speed and front steering angle.

    Use world z up, body x forward and positive left turns. Supply wheelbase
    in meters, signed rear speed in m/s and steering in radians. Optional
    independent per-sample control standard deviations use the same units.
    The gyro determines attitude. Steering only predicts translation.
    """

    wheelbase: float
    speed: float
    steering: float
    speed_std: float = 0.0
    steering_std: float = 0.0

    def __post_init__(self) -> None:
        """Require valid geometry, controls and control uncertainty."""
        if not isfinite(self.wheelbase) or self.wheelbase <= 0:
            raise ValueError("wheelbase must be finite and positive")
        if not isfinite(self.speed) or not abs(self.steering) < pi / 2:
            raise ValueError(
                "expected finite speed and steering strictly between ±pi/2"
            )
        if not all(isfinite(s) and s >= 0 for s in (self.speed_std, self.steering_std)):
            raise ValueError(
                "control standard deviations must be finite and nonnegative"
            )

    def acceleration(self, state: Nominal) -> hamilton.Vector:
        """Return centripetal acceleration for held controls plus residual."""
        r = np.asarray(hamilton.to_rotation_matrix(state.attitude))
        x, y = r[:2, 0]
        length = hypot(x, y)
        if length < 1e-10:
            raise ValueError("vertical forward axis has no planar heading")
        normal = np.array([-y, x, 0.0]) / length
        return components(
            normal * (self.speed**2 * tan(self.steering) / self.wheelbase)
            + (state.residual_acceleration or (0.0, 0.0, 0.0))
        )

    def __call__(self, state: Nominal, dt: float) -> TranslationStep:
        """Integrate a constant-curvature arc from the initial projected heading."""
        _check_plain_step(state, dt)
        r = np.asarray(hamilton.to_rotation_matrix(state.attitude))
        forward = r[:2, 0]
        length = hypot(*forward)
        if length < 1e-10:
            raise ValueError("vertical forward axis has no planar heading")
        heading = forward / length
        d_heading = (
            (np.eye(2) - np.outer(heading, heading))
            @ (-r[:2] @ hamilton.skew_matrix((1.0, 0.0, 0.0)))
            / length
        )
        travel = self.speed * dt
        curvature = tan(self.steering) / self.wheelbase
        turn = travel * curvature
        half = 0.5 * turn
        sinc = sin(half) / half if half else 1.0
        mid = np.array([[cos(half), -sin(half)], [sin(half), cos(half)]])
        end = mid @ mid
        displacement = travel * sinc * mid
        position = np.array(state.position)
        position[:2] += displacement @ heading
        velocity = np.zeros(3)
        velocity[:2] = self.speed * end @ heading
        jacobian = np.zeros((6, state.dimension))
        jacobian[:3, :3] = np.eye(3)
        jacobian[:2, 6:9] = displacement @ d_heading
        jacobian[3:5, 6:9] = self.speed * end @ d_heading
        # Wheel speed fixes the baseline each step. Residual acceleration
        # represents departures from this arc over the current interval.
        if state.residual_acceleration is not None:
            jacobian[:3, 15:] = 0.5 * dt**2 * np.eye(3)
            jacobian[3:, 15:] = dt * np.eye(3)
            position += 0.5 * dt**2 * np.asarray(state.residual_acceleration)
            velocity += dt * np.asarray(state.residual_acceleration)
        noise = None
        if self.speed_std or self.steering_std:
            left = np.array([[0.0, -1.0], [1.0, 0.0]])
            d_sinc = -half / 3 if abs(half) < 1e-5 else (cos(half) - sinc) / half
            d_turn = np.array(
                [dt * curvature, travel / (self.wheelbase * cos(self.steering) ** 2)]
            )
            controls = np.zeros((6, 2))
            controls[:2] = np.outer(
                0.5 * travel * (d_sinc * np.eye(2) + sinc * left) @ mid @ heading,
                d_turn,
            )
            controls[:2, 0] += dt * sinc * mid @ heading
            controls[3:5] = np.outer(self.speed * left @ end @ heading, d_turn)
            controls[3:5, 0] += end @ heading
            scaled = controls * [self.speed_std, self.steering_std]
            noise = scaled @ scaled.T
        return TranslationStep(
            position=components(position),
            velocity=components(velocity),
            jacobian=jacobian,
            noise=noise,
        )
