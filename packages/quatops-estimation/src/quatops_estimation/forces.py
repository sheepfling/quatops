"""Composable world-frame accelerations for inertial Cartesian navigation."""

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from math import hypot, isfinite
from types import MappingProxyType
from typing import Self

import numpy as np

from quatops.python import hamilton

from ._filter import components, vector
from ._integration import rk4
from ._transform import checked_matrix
from .eskf import MotionModel, Nominal, State, TranslationStep
from .inference import Partition
from .parameters import ParameterModel, ParameterStep

__all__ = [
    "BodyThrust",
    "CentralGravity",
    "Force",
    "ForceEvaluation",
    "TranslationalDynamics",
    "UniformGravity",
]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ForceEvaluation:
    """World acceleration in m/s² and its 3-by-dimension local state derivative."""

    acceleration: np.ndarray
    jacobian: np.ndarray


class Force(ABC):
    """One additive acceleration term, excluding any shared residual acceleration."""

    __slots__ = ()

    @abstractmethod
    def evaluate(self, state: Nominal, elapsed: float) -> ForceEvaluation:
        """Evaluate at a stage state and seconds since the interval began."""

    def parameter_rates(self, state: Nominal) -> dict[str, float]:
        """Supply constant, state-independent rates of owned additive parameters."""
        return {}

    def dependencies(self, state: Nominal) -> tuple[int, ...]:
        """Return all potentially influential axes, conservatively all by default."""
        return tuple(range(state.dimension))


@dataclass(frozen=True, slots=True, kw_only=True)
class UniformGravity(Force):
    """Constant world vector in m/s² for a local nonrotating frame."""

    gravity: hamilton.Vector

    def __post_init__(self) -> None:
        """Snapshot the finite acceleration vector."""
        object.__setattr__(self, "gravity", components(vector(self.gravity)))

    def evaluate(self, state: Nominal, elapsed: float) -> ForceEvaluation:
        """Return the prescribed acceleration with zero state sensitivity."""
        return ForceEvaluation(
            acceleration=np.asarray(self.gravity),
            jacobian=np.zeros((3, state.dimension)),
        )

    def dependencies(self, state: Nominal) -> tuple[int, ...]:
        """Uniform gravity has no state dependence."""
        return ()


@dataclass(frozen=True, slots=True, kw_only=True)
class CentralGravity(Force):
    """Two-body gravity with optional unnormalized J2 about inertial z.

    Supply mu in m³/s². Set radius in meters to enforce an exterior domain.
    A nonzero J2 requires this reference radius. The origin is the attracting
    body's center. Axes are nonrotating and no centrifugal term is included.
    """

    mu: float
    radius: float = 0.0
    j2: float = 0.0

    def __post_init__(self) -> None:
        """Validate the gravitational parameter and reference sphere."""
        if not isfinite(self.mu) or self.mu <= 0:
            raise ValueError("mu must be positive and finite")
        if (
            not isfinite(self.radius)
            or self.radius < 0
            or not isfinite(self.j2)
            or (self.j2 and not self.radius)
        ):
            raise ValueError(
                "expected nonnegative radius and finite J2 with positive radius when enabled"
            )

    def dependencies(self, state: Nominal) -> tuple[int, ...]:
        """The field depends on Cartesian position."""
        return (0, 1, 2)

    def evaluate(self, state: Nominal, elapsed: float) -> ForceEvaluation:
        """Return acceleration and its gravity gradient at an exterior point."""
        r = hypot(*state.position)
        if not isfinite(r) or r == 0 or r < self.radius:
            raise ValueError("gravity requires a nonzero exterior position")
        u = np.asarray(state.position) / r
        scale = self.mu / r / r
        identity = np.eye(3)
        radial = np.outer(u, u)
        acceleration = -scale * u
        gradient = (scale / r) * (3 * radial - identity)
        if self.j2:
            axis = np.array([0.0, 0.0, 1.0])
            z = u[2]
            k = 1.5 * self.j2 * scale * (self.radius / r) ** 2
            shape = (5 * z * z - 1) * u - 2 * z * axis
            acceleration += k * shape
            # Differentiate the angular shape and the r^-4 amplitude separately.
            angular = (5 * z * z - 1) * identity + np.outer(10 * z * u - 2 * axis, axis)
            gradient += (k / r) * (
                angular @ (identity - radial) - 4 * np.outer(shape, u)
            )
        jacobian = np.zeros((3, state.dimension))
        jacobian[:, :3] = gradient
        return ForceEvaluation(acceleration=acceleration, jacobian=jacobian)


@dataclass(frozen=True, slots=True, kw_only=True)
class BodyThrust(Force):
    """Body thrust in N and initial mass in kg, with fixed kg/s consumed.

    Call initialize for persistent estimated thrust and mass. Otherwise
    supply the interval-start mass for every prediction.
    """

    thrust: hamilton.Vector
    mass: float
    mass_flow: float = 0.0

    def __post_init__(self) -> None:
        """Validate thrust, positive mass and nonnegative mass flow."""
        object.__setattr__(self, "thrust", components(vector(self.thrust)))
        if (
            not isfinite(self.mass)
            or self.mass <= 0
            or not isfinite(self.mass_flow)
            or self.mass_flow < 0
        ):
            raise ValueError("expected positive mass and nonnegative finite mass flow")

    def initialize(self, state: State, *, prior: np.ndarray) -> State:
        """Append body thrust x/y/z and mass with a joint 4×4 prior in N and kg."""
        return state.with_parameters(
            dict(zip(_BURN, (*self.thrust, self.mass), strict=True)), prior=prior
        )

    def parameter_rates(self, state: Nominal) -> dict[str, float]:
        """Deplete estimated mass while retaining all three body thrust components."""
        return {"mass_kg": -self.mass_flow} if self._estimated(state) else {}

    def _estimated(self, state: Nominal) -> bool:
        count = sum(name in state.parameters for name in _BURN)
        if count not in (0, 4):
            raise ValueError("incomplete thrust and mass parameters")
        return count == 4

    def dependencies(self, state: Nominal) -> tuple[int, ...]:
        """Include all estimated propulsion coordinates and body angles."""
        start = state.dimension - len(state.parameters)
        return (
            6,
            7,
            8,
            *(i for i, name in enumerate(state.parameters, start) if name in _BURN),
        )

    def evaluate(self, state: Nominal, elapsed: float) -> ForceEvaluation:
        """Use stage mass when estimated and elapsed-time depletion otherwise."""
        estimated = self._estimated(state)
        mass = (
            state.parameters["mass_kg"]
            if estimated
            else self.mass - elapsed * self.mass_flow
        )
        if not isfinite(elapsed) or elapsed < 0 or mass <= 0:
            raise ValueError(
                "expected nonnegative elapsed time and positive remaining mass"
            )
        force = (
            np.array([state.parameters[k] for k in _BURN[:3]])
            if estimated
            else np.asarray(self.thrust)
        )
        rotation = np.asarray(hamilton.to_rotation_matrix(state.attitude))
        specific = force / mass
        acceleration = rotation @ specific
        jacobian = np.zeros((3, state.dimension))
        jacobian[:, 6:9] = -rotation @ hamilton.skew_matrix(specific)
        if estimated:
            axes = {
                name: i
                for i, name in enumerate(
                    state.parameters, state.dimension - len(state.parameters)
                )
            }
            jacobian[:, [axes[k] for k in _BURN[:3]]] = rotation / mass
            jacobian[:, axes["mass_kg"]] = -acceleration / mass
        return ForceEvaluation(acceleration=acceleration, jacobian=jacobian)


_BURN = ("thrust_x", "thrust_y", "thrust_z", "mass_kg")


@dataclass(frozen=True, slots=True, kw_only=True)
class TranslationalDynamics(MotionModel):
    """Integrate summed accelerations and their coupled sensitivities by RK4.

    Navigation predictors bind the raw gyro sample automatically. For direct
    calls use with_gyro or leave gyro unset to hold attitude fixed. Split at
    control changes. Biases and residual acceleration are held across substeps.
    Optional named scalar models evolve during RK stages. Independent scalar
    innovations enter at step end and affect motion on subsequent predictions.
    Unassigned parameters keep their force-defined rates or remain constant.
    """

    forces: Sequence[Force]
    substeps: int = 1
    gyro: hamilton.Vector | None = None
    parameter_models: Mapping[str, ParameterModel] = field(
        default_factory=dict[str, ParameterModel], hash=False
    )

    def __post_init__(self) -> None:
        """Fix the membership and order of the force combination."""
        if type(self.substeps) is not int or self.substeps < 1:
            raise ValueError("expected positive integer substeps")
        if self.gyro is not None:
            object.__setattr__(self, "gyro", components(vector(self.gyro)))
        object.__setattr__(
            self, "parameter_models", MappingProxyType(dict(self.parameter_models))
        )
        terms = tuple(self.forces)
        if not terms:
            raise ValueError("expected at least one Force")
        object.__setattr__(self, "forces", terms)

    def with_gyro(self, gyro: hamilton.Vector) -> Self:
        """Use a raw body rate in rad/s for attitude at each integration stage."""
        return replace(self, gyro=gyro)

    def _evaluate(self, state: Nominal, elapsed: float) -> ForceEvaluation:
        acceleration = np.zeros(3)
        jacobian = np.zeros((3, state.dimension))
        for force in self.forces:
            term = force.evaluate(state, elapsed)
            acceleration += vector(term.acceleration)
            jacobian += checked_matrix(term.jacobian, 3, state.dimension)
        if state.residual_acceleration is not None:
            acceleration += state.residual_acceleration
            jacobian[:, 15:18] += np.eye(3)
        return ForceEvaluation(acceleration=acceleration, jacobian=jacobian)

    def acceleration(self, state: Nominal) -> hamilton.Vector:
        """Project net acceleration including the residual exactly once."""
        return components(self._evaluate(state, 0.0).acceleration)

    def prediction_partition(self, state: Nominal) -> Partition:
        """Include stage velocity and residual feedback for position-dependent loads."""
        active = {axis for term in self.forces for axis in term.dependencies(state)}
        active.update(
            i
            for i, name in enumerate(
                state.parameters, state.dimension - len(state.parameters)
            )
            if name in self.parameter_models
        )
        if any(type(i) is not int or not 0 <= i < state.dimension for i in active):
            raise ValueError("invalid force dependency")
        if self.gyro is not None and active.intersection(range(6, 9)):
            active.update(range(12, 15))
        if active.intersection(range(3)):
            active.update(range(3, 6))
        if active.intersection(range(6)) and state.residual_acceleration is not None:
            active.update(range(15, 18))
        return Partition(
            nonlinear=tuple(sorted(active)),
            linear=tuple(i for i in range(state.dimension) if i not in active),
        )

    def projection_partition(self, state: Nominal, *, body: bool) -> Partition:
        """Include attitude for body-axis PVA even when forces are world-fixed."""
        partition = self.prediction_partition(state)
        if not body:
            return partition
        return Partition(
            nonlinear=tuple(sorted(set(partition.nonlinear).union(range(6, 9)))),
            linear=tuple(i for i in partition.linear if i not in range(6, 9)),
        )

    def __call__(self, state: Nominal, dt: float) -> TranslationStep:
        """Advance position and velocity and differentiate the complete RK4 step."""
        if not isfinite(dt) or dt <= 0:
            raise ValueError("expected positive finite dt")
        n = state.dimension
        parameter_rates: dict[str, float] = {}
        for force in self.forces:
            changes = force.parameter_rates(state)
            if (
                parameter_rates.keys() & changes.keys()
                or not changes.keys() <= state.parameters.keys()
            ):
                raise ValueError(
                    "parameter rates require distinct existing state coordinates"
                )
            parameter_rates.update(changes)

        if (
            not self.parameter_models.keys() <= state.parameters.keys()
            or self.parameter_models.keys() & parameter_rates.keys()
        ):
            raise ValueError(
                "scalar models require existing parameters without force-defined rates"
            )
        axes = {
            name: i
            for i, name in enumerate(state.parameters, n - len(state.parameters))
            if name in self.parameter_models
        }

        def steps(t: float) -> dict[str, ParameterStep]:
            return {
                name: model(state.parameters[name], t)
                for name, model in self.parameter_models.items()
            }

        def parameters(
            t: float, updates: Mapping[str, ParameterStep]
        ) -> Mapping[str, float]:
            if not parameter_rates and not updates:
                return state.parameters
            return {
                k: updates[k].value
                if k in updates
                else v + t * parameter_rates.get(k, 0.0)
                for k, v in state.parameters.items()
            }

        rotating = self.gyro is not None and any(
            set(force.dependencies(state)).intersection(range(6, 9))
            for force in self.forces
        )
        rate = np.asarray(self.gyro) - state.gyro_bias if rotating else None
        # PV, local variational columns, then optional raw gyro sensitivity.
        initial = np.column_stack(
            [
                np.asarray((*state.position, *state.velocity)),
                np.eye(6, n + 3 if rotating else n),
            ]
        )

        def rhs(elapsed: float, stage: np.ndarray) -> np.ndarray:
            angle = rate * elapsed if rate is not None else None
            attitude = (
                state.attitude
                if angle is None
                else hamilton.boxplus(state.attitude, angle, frame="body")
            )
            updates = steps(elapsed) if axes else {}
            point = Nominal(
                position=components(stage[:3, 0]),
                velocity=components(stage[3:, 0]),
                attitude=attitude,
                accel_bias=state.accel_bias,
                gyro_bias=state.gyro_bias,
                parameters=parameters(elapsed, updates),
                residual_acceleration=state.residual_acceleration,
            )
            term = self._evaluate(point, elapsed)
            rates = np.empty_like(stage)
            rates[:3] = stage[3:]
            rates[3:, 0] = term.acceleration
            rates[3:, 1:] = term.jacobian[:, :6] @ stage[:, 1:]
            direct = term.jacobian[:, 6:]
            for name, axis in axes.items():
                direct[:, axis - 6] *= updates[name].derivative
            if angle is not None:
                body = direct[:, :3].copy()
                direct[:, :3] = (
                    body
                    @ np.asarray(
                        hamilton.to_rotation_matrix(hamilton.from_rotvec(angle))
                    ).T
                )
                gyro = body @ np.asarray(hamilton.so3_right_jacobian(angle)) * elapsed
                direct[:, 6:9] -= gyro
                rates[3:, -3:] += gyro
            rates[3:, 7 : n + 1] += direct
            return rates

        final = initial
        h = dt / self.substeps
        for i in range(self.substeps):
            final = rk4(final, h, rhs, start=i * h)
        count = len(state.parameters)
        jacobian = np.eye(6 + count, n)
        jacobian[:6] = final[:, 1 : n + 1]
        if count:
            jacobian[6:] = np.eye(n)[-count:]
        updates = steps(dt)
        noise = None
        if axes:
            noise = np.zeros((6 + count, 6 + count))
            for name, axis in axes.items():
                step = updates[name]
                row = 6 + count + axis - n
                jacobian[row, axis] = step.derivative
                noise[row, row] = step.variance
        return TranslationStep(
            noise=noise,
            position=components(final[:3, 0]),
            velocity=components(final[3:, 0]),
            parameters=parameters(dt, updates),
            gyro_jacobian=np.pad(final[:, -3:], ((0, count), (0, 0)))
            if rotating
            else None,
            jacobian=jacobian,
        )
