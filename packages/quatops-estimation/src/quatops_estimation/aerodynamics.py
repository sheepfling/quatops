"""World-frame aerodynamic translation under interval-held conditions."""

from collections.abc import Sequence
from dataclasses import dataclass, replace
from math import exp, hypot, isfinite
from typing import Literal, Self, get_args

import numpy as np
from numpy.typing import ArrayLike

from quatops.python import hamilton

from ._chain import free_flow
from ._filter import components, covariance, vector
from ._integration import rk4
from .chains import Transition
from .eskf import MotionModel, Nominal, State, Translation, TranslationStep
from .forces import Force, ForceEvaluation
from .inference import Partition

__all__ = ["Aerodynamics", "ExponentialAtmosphere", "Load", "Representation"]

type Representation = Literal["scalar", "cartesian", "vtc"]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Load:
    """Aerodynamic acceleration and local derivatives at fixed wind and reference."""

    acceleration: np.ndarray
    velocity_jacobian: np.ndarray
    coefficient_jacobian: np.ndarray
    density_derivative: np.ndarray

    def acceleration_covariance(self, coefficient_covariance: np.ndarray) -> np.ndarray:
        """Project 1×1 or 3×3 coefficient covariance at fixed flow and density."""
        j = self.coefficient_jacobian
        return j @ covariance(coefficient_covariance, j.shape[1]) @ j.T


@dataclass(frozen=True, slots=True, kw_only=True)
class Aerodynamics(MotionModel, Force):
    """Prescribed air density (kg/m³), world wind (m/s) and coefficients (m²/kg).

    Include the area, inverse mass and dynamic pressure factor 1/2 in
    coefficient. Positive scalar means drag. Cartesian components use
    world axes. VTC components use relative velocity V, transverse
    T = unit(reference_axis × V), and C = V × T, with negative V for drag.
    Include gravity in external_acceleration (world m/s²) when applicable.
    """

    representation: Representation
    coefficient: float | hamilton.Vector
    density: float
    wind: hamilton.Vector = (0.0, 0.0, 0.0)
    reference_axis: hamilton.Vector = (0.0, 0.0, 1.0)
    external_acceleration: hamilton.Vector = (0.0, 0.0, 0.0)

    @classmethod
    def csac(
        cls,
        *,
        coefficient: float,
        density: float,
        wind: hamilton.Vector = (0.0, 0.0, 0.0),
        external_acceleration: hamilton.Vector = (0.0, 0.0, 0.0),
    ) -> Self:
        """Build a constant scalar aerospace coefficient model, positive for drag."""
        return cls(
            representation="scalar",
            coefficient=coefficient,
            density=density,
            wind=wind,
            external_acceleration=external_acceleration,
        )

    @classmethod
    def cvac(
        cls,
        *,
        coefficient: hamilton.Vector,
        frame: Literal["cartesian", "vtc"],
        density: float,
        wind: hamilton.Vector = (0.0, 0.0, 0.0),
        reference_axis: hamilton.Vector = (0.0, 0.0, 1.0),
        external_acceleration: hamilton.Vector = (0.0, 0.0, 0.0),
    ) -> Self:
        """Build a constant vector aerospace coefficient model in explicit axes.

        Cartesian coefficients remain fixed in the world. VTC components
        follow the flow and use negative longitudinal coefficients for drag.
        """
        if frame not in ("cartesian", "vtc"):
            raise ValueError("CVAC requires a Cartesian or VTC frame")
        return cls(
            representation=frame,
            coefficient=coefficient,
            density=density,
            wind=wind,
            reference_axis=reference_axis,
            external_acceleration=external_acceleration,
        )

    def __post_init__(self) -> None:
        """Check the coefficient layout and normalize the chart reference."""
        if self.representation not in get_args(Representation.__value__):
            raise ValueError("unknown aerodynamic representation")
        if not isfinite(self.density) or self.density < 0:
            raise ValueError("expected finite nonnegative density")
        if self.representation == "scalar":
            if not isinstance(self.coefficient, (float, int)) or not isfinite(
                self.coefficient
            ):
                raise ValueError("expected a finite scalar coefficient")
        else:
            object.__setattr__(
                self, "coefficient", components(vector(self.coefficient))
            )
        object.__setattr__(self, "wind", components(vector(self.wind)))
        object.__setattr__(
            self,
            "external_acceleration",
            components(vector(self.external_acceleration)),
        )
        axis = vector(self.reference_axis)
        norm = hypot(*axis)
        if not norm:
            raise ValueError("expected nonzero reference axis")
        object.__setattr__(self, "reference_axis", components(axis / norm))

    def coefficient_transition(
        self,
        dt: float,
        *,
        spectral_density: np.ndarray | None = None,
        increment: np.ndarray | None = None,
        constant_rate: bool = False,
    ) -> Transition:
        """Propagate a separate uncertain coefficient or [coefficient, rate].

        Omit both matrices for deterministic evolution. Supply covariance
        per second for continuous diffusion and covariance per event only
        on steps admitting a jump. Both drive the coefficient directly.
        Fixed known coefficients need no transition. The navigation filter
        does not automatically estimate these additional states.
        """
        if not isfinite(dt) or dt < 0:
            raise ValueError("dt must be finite and nonnegative")
        size = 1 if self.representation == "scalar" else 3
        phi = np.kron(free_flow(2 if constant_rate else 1, dt), np.eye(size))
        noise = np.zeros_like(phi)
        if spectral_density is not None:
            noise[:size, :size] += dt * covariance(spectral_density, size)
        if increment is not None:
            noise[:size, :size] += covariance(increment, size)
        return Transition(phi=phi, noise=noise)

    def _names(self) -> tuple[str, ...]:
        if self.representation == "scalar":
            return ("drag",)
        if self.representation == "vtc":
            return ("vtc_v", "vtc_t", "vtc_c")
        return ("cartesian_x", "cartesian_y", "cartesian_z")

    def initialize(self, state: State, *, prior: np.ndarray) -> State:
        """Estimate the configured coefficients jointly with navigation.

        Supply an independent 1×1 or 3×3 covariance in coefficient order.
        Subsequent predictions use the state's current coefficient estimate.
        """
        return state.with_parameters(
            dict(
                zip(
                    self._names(), np.atleast_1d(self.coefficient).tolist(), strict=True
                )
            ),
            prior=prior,
        )

    def load(self, velocity: ArrayLike) -> Load:
        """Evaluate the air load at world velocity, excluding external forces.

        Zero relative speed yields zero load and first derivatives. Nonzero
        flow parallel to the VTC reference has no defined transverse axis.
        """
        return self._load(vector(velocity), np.atleast_1d(self.coefficient))

    def _basis(self, v: np.ndarray) -> np.ndarray:
        """Map coefficients to world axes for one or many unit flow directions."""
        if self.representation == "cartesian":
            return np.eye(3)
        if self.representation == "scalar":
            return -v[..., None]
        cross = np.cross(self.reference_axis, v)
        length = np.linalg.norm(cross, axis=-1, keepdims=True)
        if np.any((length <= 1e-10) & np.any(v != 0.0, axis=-1, keepdims=True)):
            raise ValueError("singular VTC reference for this flow")
        transverse = cross / np.where(length > 0.0, length, 1.0)
        return np.stack((v, transverse, np.cross(v, transverse)), axis=-1)

    def propagate_many(self, states: Sequence[Nominal], dt: float) -> list[Translation]:
        """Integrate a sigma cloud together without differentiating each sample."""
        if not isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        if not states:
            return []
        alpha = np.array([self._coefficients(s) for s in states])
        forcing = self.external_acceleration + np.array(
            [s.residual_acceleration or (0.0, 0.0, 0.0) for s in states]
        )
        initial = np.array([[s.position, s.velocity] for s in states])

        def rhs(elapsed: float, y: np.ndarray) -> np.ndarray:
            velocity = y[:, 1]
            u = velocity - self.wind
            speed = np.linalg.norm(u, axis=1, keepdims=True)
            direction = u / np.where(speed > 0.0, speed, 1.0)
            axes = self._basis(direction)
            load = (axes @ alpha[..., None])[..., 0]
            return np.stack(
                [velocity, forcing + self.density * speed**2 * load], axis=1
            )

        end = rk4(initial, dt, rhs)
        return [
            Translation(
                position=components(out[0]),
                velocity=components(out[1]),
                parameters=s.parameters,
            )
            for s, out in zip(states, end, strict=True)
        ]

    def _load(self, velocity: np.ndarray, alpha: np.ndarray) -> Load:
        u = velocity - self.wind
        speed = hypot(*u)
        if speed == 0:
            return Load(
                acceleration=np.zeros(3),
                velocity_jacobian=np.zeros((3, 3)),
                coefficient_jacobian=np.zeros((3, len(alpha))),
                density_derivative=np.zeros(3),
            )
        v = u / speed
        basis = self._basis(v)
        dv = (np.eye(3) - np.outer(v, v)) / speed
        if self.representation == "cartesian":
            derivative = np.zeros((3, 3))
        elif self.representation == "scalar":
            derivative = -alpha[0] * dv
        else:
            cross = np.cross(self.reference_axis, v)
            length = hypot(*cross)
            t = basis[:, 1]
            dt = (
                (np.eye(3) - np.outer(t, t))
                @ hamilton.skew_matrix(self.reference_axis)
                @ dv
                / length
            )
            dc = (
                np.asarray(hamilton.skew_matrix(v)) @ dt
                - np.asarray(hamilton.skew_matrix(t)) @ dv
            )
            derivative = alpha[0] * dv + alpha[1] * dt + alpha[2] * dc
        direction = basis @ alpha
        density_derivative = speed**2 * direction
        return Load(
            acceleration=self.density * density_derivative,
            density_derivative=density_derivative,
            coefficient_jacobian=self.density * speed**2 * basis,
            velocity_jacobian=self.density
            * (2 * np.outer(direction, u) + speed**2 * derivative),
        )

    def _coefficients(self, state: Nominal) -> np.ndarray:
        if state.parameters and tuple(state.parameters) != self._names():
            raise ValueError(
                "motion parameters do not match aerodynamic representation"
            )
        return (
            np.array(list(state.parameters.values()))
            if state.parameters
            else np.atleast_1d(self.coefficient)
        )

    def dependencies(self, state: Nominal) -> tuple[int, ...]:
        """Air loads depend on velocity and estimated coefficients."""
        return (
            *range(3, 6),
            *range(state.dimension - len(state.parameters), state.dimension),
        )

    def evaluate(self, state: Nominal, elapsed: float) -> ForceEvaluation:
        """Supply air load and configured external acceleration for composition."""
        load = self._load(np.asarray(state.velocity), self._coefficients(state))
        jacobian = np.zeros((3, state.dimension))
        jacobian[:, 3:6] = load.velocity_jacobian
        if state.parameters:
            jacobian[:, -len(state.parameters) :] = load.coefficient_jacobian
        return ForceEvaluation(
            acceleration=load.acceleration + self.external_acceleration,
            jacobian=jacobian,
        )

    def prediction_partition(self, state: Nominal) -> Partition:
        """RK4 intermediate velocities depend on all augmented coordinates."""
        return Partition(
            nonlinear=(*range(3, 6), *range(15, state.dimension)),
            linear=(*range(3), *range(6, 15)),
        )

    def projection_partition(self, state: Nominal, *, body: bool) -> Partition:
        """At fixed flow and rotation, coefficients and residuals enter linearly."""
        return Partition(
            nonlinear=tuple(range(3, 9 if body else 6)),
            linear=(*range(3), *range(15, state.dimension)),
        )

    def acceleration_response(
        self, state: Nominal, directions: np.ndarray
    ) -> np.ndarray:
        """Map affine coefficient and residual columns at fixed flow."""
        response = np.zeros((3, directions.shape[1]))
        if state.residual_acceleration is not None:
            response += directions[15:18]
        count = len(state.parameters)
        if count:
            response += self.net_load(state).coefficient_jacobian @ directions[-count:]
        return response

    def net_load(self, state: Nominal) -> Load:
        """Net acceleration and air-load partials with the current state coefficients."""
        load = self._load(np.asarray(state.velocity), self._coefficients(state))
        return replace(
            load,
            acceleration=load.acceleration
            + self.external_acceleration
            + (state.residual_acceleration or (0.0, 0.0, 0.0)),
        )

    def acceleration(self, state: Nominal) -> hamilton.Vector:
        """Evaluate net world acceleration using the current coefficient estimate."""
        return components(self.net_load(state).acceleration)

    def __call__(self, state: Nominal, dt: float) -> TranslationStep:
        """Advance nominal translation and its sensitivities by one RK4 step.

        Choose dt small enough to resolve changes in velocity and flow.
        Any residual world acceleration is held over the step.
        """
        if not isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        # Column zero is the mean. Other columns differentiate with respect
        # to initial velocity and, when present, residual acceleration.
        count = len(state.parameters)
        alpha = self._coefficients(state)
        augmented = state.residual_acceleration is not None
        y = np.zeros((6, (7 if augmented else 4) + count))
        y[:3, 0] = state.position
        y[3:, 0] = state.velocity
        y[3:, 1:4] = np.eye(3)
        forcing = np.zeros_like(y[3:])
        forcing[:, 0] = self.external_acceleration
        if state.residual_acceleration is not None:
            forcing[:, 0] += state.residual_acceleration
            forcing[:, 4:7] = np.eye(3)

        def rhs(elapsed: float, stage: np.ndarray) -> np.ndarray:
            load = self._load(stage[3:, 0], alpha)
            rates = np.empty_like(stage)
            rates[:3] = stage[3:]
            rates[3:, 0] = load.acceleration
            rates[3:, 1:] = load.velocity_jacobian @ stage[3:, 1:]
            if count:
                rates[3:, -count:] += load.coefficient_jacobian
            rates[3:] += forcing
            return rates

        y = rk4(y, dt, rhs)
        jacobian = np.eye(6 + count, state.dimension)
        jacobian[:6, 3:6] = y[:, 1:4]
        if augmented:
            jacobian[:6, 15:18] = y[:, 4:7]
        if count:
            jacobian[6:] = 0.0
            jacobian[6:, -count:] = np.eye(count)
            jacobian[:6, -count:] = y[:, -count:]
        return TranslationStep(
            position=components(y[:3, 0]),
            velocity=components(y[3:, 0]),
            jacobian=jacobian,
            parameters=state.parameters,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class ExponentialAtmosphere(Force):
    """Single-scale-height air load in planet-centered inertial coordinates.

    The supplied Aerodynamics density is the density at radius (m). Above
    that sphere density decays by a factor of e per scale_height (m).
    Air velocity is angular_velocity (inertial rad/s) crossed with position,
    plus the supplied wind. External acceleration remains independent of air.
    """

    air: Aerodynamics
    radius: float
    scale_height: float
    angular_velocity: hamilton.Vector = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        """Validate the atmospheric length scales and rotation rate."""
        if not all(isfinite(s) and s > 0 for s in (self.radius, self.scale_height)):
            raise ValueError("radius and scale height must be positive and finite")
        object.__setattr__(
            self, "angular_velocity", components(vector(self.angular_velocity))
        )

    def dependencies(self, state: Nominal) -> tuple[int, ...]:
        """Add position dependence through density and air velocity."""
        return (0, 1, 2, *self.air.dependencies(state))

    def evaluate(self, state: Nominal, elapsed: float) -> ForceEvaluation:
        """Include density and air-rotation gradients in the acceleration derivative."""
        r = hypot(*state.position)
        if not isfinite(r) or r < self.radius:
            raise ValueError("atmosphere requires an exterior position")
        position = np.asarray(state.position)
        density = self.air.density * exp(-(r - self.radius) / self.scale_height)
        spin = np.asarray(hamilton.skew_matrix(self.angular_velocity))
        local = replace(
            self.air,
            density=density,
            wind=components(self.air.wind + spin @ position),
            external_acceleration=(0.0, 0.0, 0.0),
        )
        term = local.evaluate(state, elapsed)
        # Only air acceleration scales with density. The gradient of log
        # density stays finite even when the exponential underflows to zero.
        gradient = -(position / r) / self.scale_height
        term.jacobian[:, :3] = (
            np.outer(term.acceleration, gradient) - term.jacobian[:, 3:6] @ spin
        )
        return ForceEvaluation(
            acceleration=term.acceleration + self.air.external_acceleration,
            jacobian=term.jacobian,
        )
