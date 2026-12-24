"""Composable world-frame accelerations for inertial Cartesian navigation."""

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from math import hypot, isfinite

import numpy as np

from quatops.python import hamilton

from ._filter import components, vector
from ._integration import rk4
from ._transform import checked_matrix
from .eskf import MotionModel, Nominal, TranslationStep
from .inference import Partition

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
    """Body thrust in N with supplied interval-start mass and constant mass loss.

    Mass is prescribed in kg and flow in kg/s. Supply the new mass on each
    interval. Attitude is held at the start orientation during translation.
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

    def dependencies(self, state: Nominal) -> tuple[int, ...]:
        """Thrust direction depends on body attitude."""
        return (6, 7, 8)

    def evaluate(self, state: Nominal, elapsed: float) -> ForceEvaluation:
        """Rotate specific thrust and differentiate with respect to local body angle."""
        mass = self.mass - elapsed * self.mass_flow
        if not isfinite(elapsed) or elapsed < 0 or mass <= 0:
            raise ValueError(
                "expected nonnegative elapsed time and positive remaining mass"
            )
        rotation = np.asarray(hamilton.to_rotation_matrix(state.attitude))
        specific = np.asarray(self.thrust) / mass
        jacobian = np.zeros((3, state.dimension))
        jacobian[:, 6:9] = -rotation @ hamilton.skew_matrix(specific)
        return ForceEvaluation(acceleration=rotation @ specific, jacobian=jacobian)


@dataclass(frozen=True, slots=True, kw_only=True)
class TranslationalDynamics(MotionModel):
    """Integrate summed accelerations and their coupled sensitivities by RK4.

    One interval holds attitude, biases, residual acceleration and named
    parameters fixed across all substeps. Split at control changes and use short intervals to
    resolve attitude changes. The navigation predictor advances rotation.
    """

    forces: Sequence[Force]
    substeps: int = 1

    def __post_init__(self) -> None:
        """Fix the membership and order of the force combination."""
        if type(self.substeps) is not int or self.substeps < 1:
            raise ValueError("expected positive integer substeps")
        terms = tuple(self.forces)
        if not terms:
            raise ValueError("expected at least one Force")
        object.__setattr__(self, "forces", terms)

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
        if any(type(i) is not int or not 0 <= i < state.dimension for i in active):
            raise ValueError("invalid force dependency")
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
        # The first column carries PV, the remaining columns its Jacobian.
        initial = np.column_stack(
            [np.asarray((*state.position, *state.velocity)), np.eye(6, n)]
        )

        def rhs(elapsed: float, stage: np.ndarray) -> np.ndarray:
            point = Nominal(
                position=components(stage[:3, 0]),
                velocity=components(stage[3:, 0]),
                attitude=state.attitude,
                accel_bias=state.accel_bias,
                gyro_bias=state.gyro_bias,
                parameters=state.parameters,
                residual_acceleration=state.residual_acceleration,
            )
            term = self._evaluate(point, elapsed)
            rates = np.empty_like(stage)
            rates[:3] = stage[3:]
            rates[3:, 0] = term.acceleration
            rates[3:, 1:] = term.jacobian[:, :6] @ stage[:, 1:]
            rates[3:, 7:] += term.jacobian[:, 6:]
            return rates

        final = initial
        h = dt / self.substeps
        for i in range(self.substeps):
            final = rk4(final, h, rhs, start=i * h)
        count = len(state.parameters)
        jacobian = np.eye(6 + count, n)
        jacobian[:6] = final[:, 1:]
        if count:
            jacobian[6:] = np.eye(n)[-count:]
        return TranslationStep(
            position=components(final[:3, 0]),
            velocity=components(final[3:, 0]),
            parameters=state.parameters,
            jacobian=jacobian,
        )
