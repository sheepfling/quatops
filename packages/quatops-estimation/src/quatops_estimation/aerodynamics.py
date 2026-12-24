"""World-frame aerodynamic translation under interval-held conditions."""

from bisect import bisect_right
from collections.abc import Sequence
from dataclasses import dataclass, replace
from itertools import pairwise
from math import exp, hypot, isfinite, log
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

__all__ = [
    "Aerodynamics",
    "DensityLevel",
    "ExponentialAtmosphere",
    "LayeredAtmosphere",
    "Load",
    "Representation",
]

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
            *(
                i
                for i, name in enumerate(
                    state.parameters, state.dimension - len(state.parameters)
                )
                if name in self._names()
            ),
        )

    def evaluate(self, state: Nominal, elapsed: float) -> ForceEvaluation:
        """Use selected air coefficients, allowing unrelated force parameters."""
        names = self._names()
        axes = {
            k: i
            for i, k in enumerate(
                state.parameters, state.dimension - len(state.parameters)
            )
        }
        estimated = any(k in axes for k in names)
        if estimated and not all(k in axes for k in names):
            raise ValueError("incomplete aerodynamic parameters")
        alpha = (
            np.array([state.parameters[k] for k in names])
            if estimated
            else np.atleast_1d(self.coefficient)
        )
        load = self._load(np.asarray(state.velocity), alpha)
        jacobian = np.zeros((3, state.dimension))
        jacobian[:, 3:6] = load.velocity_jacobian
        if estimated:
            jacobian[:, [axes[k] for k in names]] = load.coefficient_jacobian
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
        density = self.air.density * exp(-(r - self.radius) / self.scale_height)
        return _air_term(
            self.air,
            state,
            elapsed,
            self.angular_velocity,
            density,
            -1 / self.scale_height,
        )


def _air_term(
    air: Aerodynamics,
    state: Nominal,
    elapsed: float,
    angular_velocity: hamilton.Vector,
    density: float,
    slope: float,
) -> ForceEvaluation:
    position = np.asarray(state.position)
    spin = np.asarray(hamilton.skew_matrix(angular_velocity))
    local = replace(
        air,
        density=density,
        wind=components(air.wind + spin @ position),
        external_acceleration=(0.0, 0.0, 0.0),
    )
    term = local.evaluate(state, elapsed)
    gradient = slope * (position / hypot(*state.position))
    term.jacobian[:, :3] = (
        np.outer(term.acceleration, gradient) - term.jacobian[:, 3:6] @ spin
    )
    return ForceEvaluation(
        acceleration=term.acceleration + air.external_acceleration,
        jacobian=term.jacobian,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class DensityLevel:
    """Geometric altitude in meters and positive density in kg/m³."""

    altitude: float
    density: float

    def __post_init__(self) -> None:
        """Require finite values suitable for logarithmic interpolation."""
        if (
            not isfinite(self.altitude)
            or not isfinite(self.density)
            or self.density <= 0
        ):
            raise ValueError("expected finite altitude and positive finite density")


@dataclass(frozen=True, slots=True, kw_only=True)
class LayeredAtmosphere(Force):
    """Rotating spherical atmosphere with log-linear density versus altitude.

    The table replaces air.density. Air wind is additive to rigid rotation
    in rad/s. At knots use the upper layer's derivative except at the top.
    """

    air: Aerodynamics
    radius: float
    levels: Sequence[DensityLevel]
    angular_velocity: hamilton.Vector = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        """Snapshot ordered levels and check their radial domain."""
        levels = tuple(self.levels)
        if (
            not isfinite(self.radius)
            or self.radius <= 0
            or len(levels) < 2
            or self.radius + levels[0].altitude <= 0
            or any(a.altitude >= b.altitude for a, b in pairwise(levels))
        ):
            raise ValueError("expected a positive radius and increasing density levels")
        object.__setattr__(self, "levels", levels)
        object.__setattr__(
            self, "angular_velocity", components(vector(self.angular_velocity))
        )

    @classmethod
    def standard(
        cls,
        *,
        air: Aerodynamics,
        radius: float,
        angular_velocity: hamilton.Vector = (0.0, 0.0, 0.0),
    ) -> Self:
        """Use selected U.S. Standard Atmosphere 1976 densities from 0 to 500 km."""
        # Geometric km and kg/m³ from https://www.pdas.com/bigtables.html Table 1.
        samples = {
            0: 1.225,
            5: 0.73643,
            10: 0.41351,
            15: 0.19476,
            20: 0.08891,
            25: 0.040084,
            30: 0.018410,
            35: 0.0084634,
            40: 0.0039957,
            45: 0.0019663,
            50: 0.0010269,
            55: 0.00056810,
            60: 0.00030968,
            65: 0.00016321,
            70: 0.000082829,
            75: 3.9921e-5,
            80: 1.8458e-5,
            85: 8.2195e-6,
            90: 3.4400e-6,
            95: 1.3873e-6,
            100: 5.6044e-7,
            110: 9.6734e-8,
            120: 2.2199e-8,
            130: 8.1494e-9,
            150: 2.0752e-9,
            175: 6.3382e-10,
            200: 2.5407e-10,
            250: 6.0706e-11,
            300: 1.9159e-11,
            400: 2.8028e-12,
            500: 5.2148e-13,
        }
        return cls(
            air=air,
            radius=radius,
            angular_velocity=angular_velocity,
            levels=tuple(
                DensityLevel(altitude=k * 1000, density=v) for k, v in samples.items()
            ),
        )

    def dependencies(self, state: Nominal) -> tuple[int, ...]:
        """Include position through density and rotating wind."""
        return (0, 1, 2, *self.air.dependencies(state))

    def _layer(self, altitude: float) -> int:
        if not self.levels[0].altitude <= altitude <= self.levels[-1].altitude:
            raise ValueError("altitude outside density profile")
        return min(
            bisect_right(self.levels, altitude, key=lambda s: s.altitude) - 1,
            len(self.levels) - 2,
        )

    def _slope(self, i: int) -> float:
        a, b = self.levels[i], self.levels[i + 1]
        return (log(b.density) - log(a.density)) / (b.altitude - a.altitude)

    def density(self, altitude: float) -> float:
        """Return density at geometric altitude in meters, rejecting extrapolation."""
        i = self._layer(altitude)
        return self._interpolate(altitude, i, self._slope(i))

    def _interpolate(self, altitude: float, i: int, slope: float) -> float:
        a = self.levels[i]
        return exp(log(a.density) + slope * (altitude - a.altitude))

    def evaluate(self, state: Nominal, elapsed: float) -> ForceEvaluation:
        """Evaluate the load with density and rotation sensitivities."""
        h = hypot(*state.position) - self.radius
        i = self._layer(h)
        slope = self._slope(i)
        return _air_term(
            self.air,
            state,
            elapsed,
            self.angular_velocity,
            self._interpolate(h, i, slope),
            slope,
        )
