"""Shared local geometry and paired moment transforms."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import pi
from typing import Literal, Self

import numpy as np

from quatops.python import hamilton

from ._filter import covariance
from ._sigma import (
    Algorithm,
    points,
    root,
    split,
    validated_factor,
)

type Rule = Algorithm | Literal["hybrid"]


@dataclass(frozen=True, slots=True, kw_only=True)
class Partition:
    """Ordered local axes for Davis cubature. Omitted axes must be invariant.

    Sample nonlinear axes. Integrate linear axes conditionally at each
    sample. The linear map may depend on the nonlinear coordinates.
    """

    nonlinear: tuple[int, ...]
    linear: tuple[int, ...] = ()


def difference_steps(coordinates: np.ndarray) -> np.ndarray:
    """Balance roundoff and truncation independently on each local axis."""
    return float(np.cbrt(np.finfo(float).eps)) * np.maximum(
        1.0, np.abs(np.asarray(coordinates, dtype=float))
    )


class StateSpace[T](ABC):
    """Geometry of a point T and its real local error vector."""

    @abstractmethod
    def plus(self, point: T, delta: np.ndarray) -> T:
        """Inject a local displacement, rejecting invalid chart excursions."""

    @abstractmethod
    def minus(self, point: T, reference: T) -> np.ndarray:
        """Express point relative to reference in the reference tangent."""

    @abstractmethod
    def reset(self, point: T, delta: np.ndarray) -> np.ndarray:
        """Transport error columns after injecting delta at point."""

    def difference_steps(self, point: T) -> np.ndarray:
        """Return positive local differences for numerical EKF derivatives.

        The default uses unit scales in the tangent chart. Override for
        additive coordinates whose absolute magnitudes affect resolution.
        """
        return difference_steps(self.minus(point, point))

    def mean(
        self, samples: list[T], weights: np.ndarray, nominal: Callable[[], T]
    ) -> T:
        """Find the local weighted mean starting at the nominal prediction."""
        center = nominal()
        for _ in range(24):
            shift = weights @ np.array(
                [self.minus(sample, center) for sample in samples]
            )
            if np.linalg.norm(shift) < 1e-12:
                return center
            center = self.plus(center, shift)
        raise ValueError("local mean failed to converge")


class EuclideanSpace(StateSpace[np.ndarray]):
    """Additive real vectors of arbitrary length."""

    def difference_steps(self, point: np.ndarray) -> np.ndarray:
        """Scale differences by each additive coordinate's magnitude."""
        return difference_steps(point)

    def plus(self, point: np.ndarray, delta: np.ndarray) -> np.ndarray:
        """Add the displacement."""
        return point + delta

    def minus(self, point: np.ndarray, reference: np.ndarray) -> np.ndarray:
        """Subtract vectors of equal size."""
        if point.shape != reference.shape:
            raise ValueError("state dimension changed")
        return point - reference

    def reset(self, point: np.ndarray, delta: np.ndarray) -> np.ndarray:
        """Translation leaves vector axes unchanged."""
        return np.eye(len(delta))

    def mean(
        self,
        samples: list[np.ndarray],
        weights: np.ndarray,
        nominal: Callable[[], np.ndarray],
    ) -> np.ndarray:
        """Compute the arithmetic mean directly."""
        return weights @ np.asarray(samples)


class AttitudeSpace(StateSpace[hamilton.Quaternion]):
    """Unit Hamilton wxyz attitudes with right, body-local rotation errors."""

    def plus(
        self, point: hamilton.Quaternion, delta: np.ndarray
    ) -> hamilton.Quaternion:
        """Inject a rotation below the local chart cut."""
        if np.linalg.norm(delta) >= pi:
            raise ValueError("rotation exceeds local attitude chart")
        return hamilton.boxplus(point, delta, frame="body")

    def minus(
        self, point: hamilton.Quaternion, reference: hamilton.Quaternion
    ) -> np.ndarray:
        """Take the shortest unambiguous body rotation in radians."""
        d = np.asarray(hamilton.boxminus(point, reference, frame="body"))
        if np.linalg.norm(d) >= pi - 1e-10:
            raise ValueError("ambiguous rotation at the cut locus")
        return d

    def reset(self, point: hamilton.Quaternion, delta: np.ndarray) -> np.ndarray:
        """Transport body errors with the SO(3) right Jacobian."""
        return np.asarray(hamilton.so3_right_jacobian(delta))


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Estimate[T]:
    """A point and lower error factor. Treat the supplied point as immutable."""

    space: StateSpace[T]
    point: T
    factor: np.ndarray

    def __post_init__(self) -> None:
        """Check the factor against the point's local dimension."""
        zero = self.space.minus(self.point, self.point)
        if zero.ndim != 1 or not zero.size or not np.isfinite(zero).all():
            raise ValueError("expected a nonempty finite local vector")
        object.__setattr__(self, "factor", validated_factor(self.factor, len(zero)))

    @classmethod
    def from_covariance(
        cls, *, space: StateSpace[T], point: T, matrix: np.ndarray
    ) -> Self:
        """Factor a positive semidefinite local covariance once."""
        n = len(space.minus(point, point))
        if not n:
            raise ValueError("empty state")
        return cls(space=space, point=point, factor=root(covariance(matrix, n)))

    @property
    def covariance(self) -> np.ndarray:
        """Materialize the local covariance."""
        return self.factor @ self.factor.T


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Moments[V]:
    mean: V
    state_columns: np.ndarray
    output_columns: np.ndarray


def error_bounds(limits: Sequence[float], dimension: int) -> np.ndarray:
    bounds = np.asarray(limits, dtype=float)
    if (
        bounds.shape != (dimension,)
        or not np.isfinite(bounds).all()
        or np.any(bounds < 0)
    ):
        raise ValueError("expected one finite nonnegative limit per local axis")
    return bounds


def checked_matrix(value: np.ndarray, rows: int, cols: int) -> np.ndarray:
    if (
        value.shape != (rows, cols)
        or value.dtype.kind not in "iuf"
        or not np.isfinite(value).all()
    ):
        raise ValueError("invalid matrix dimensions or values")
    return value


def transform[T, V](
    prior: Estimate[T],
    evaluate: Callable[[T], V],
    target: StateSpace[V],
    algorithm: Rule,
    partition: Partition | None,
    jacobian: np.ndarray | None,
    response: Callable[[T, V, np.ndarray], np.ndarray | None] | None = None,
) -> Moments[V]:
    space, base, factor = prior.space, prior.point, prior.factor
    n = len(factor)
    if algorithm == "ekf":
        center = evaluate(base)
        m = len(target.minus(center, center))
        if jacobian is None:
            steps = space.difference_steps(base)
            if (
                steps.shape != (n,)
                or not np.isfinite(steps).all()
                or np.any(steps <= 0)
            ):
                raise ValueError("expected a finite positive difference step per axis")
            jacobian = np.column_stack(
                [
                    (
                        target.minus(evaluate(space.plus(base, d)), center)
                        - target.minus(evaluate(space.plus(base, -d)), center)
                    )
                    / (2 * step)
                    for d, step in zip(np.eye(n) * steps, steps, strict=True)
                ]
            )
        return Moments(
            mean=center,
            state_columns=factor,
            output_columns=checked_matrix(jacobian, m, n) @ factor,
        )
    block = None
    if algorithm == "hybrid":
        if partition is None:
            raise ValueError("hybrid requires a model partition")
        block = split(factor, partition.nonlinear, partition.linear)
        cloud = block.cloud
    elif algorithm in ("ckf", "ukf"):
        cloud = points(factor, unscented=algorithm == "ukf")
    else:
        raise ValueError("unknown filter algorithm")
    inputs = [space.plus(base, d) for d in cloud.offsets]
    samples = [evaluate(point) for point in inputs]
    center = target.mean(
        samples,
        cloud.mean_weights,
        lambda: (
            samples[-1] if algorithm == "ukf" or len(samples) == 1 else evaluate(base)
        ),
    )
    errors = np.array([target.minus(sample, center) for sample in samples])
    x = cloud.offsets.T * cloud.scales
    y = errors.T * cloud.scales
    if block is not None:
        # Affine response to each conditional factor column, in the same
        # input and output charts as the samples. Keep the input columns
        # paired for correction of correlated, unobserved coordinates.
        xs = [x, block.invariant]
        ys = [y, np.zeros((len(y), block.invariant.shape[1]))]
        if block.linear.shape[1]:
            for point, d, error, scale in zip(
                inputs, cloud.offsets, errors, cloud.scales, strict=True
            ):
                xs.append(block.linear * scale)
                mapped = (
                    response(point, center, block.linear)
                    if response is not None
                    else None
                )
                if mapped is None:
                    mapped = np.column_stack(
                        [
                            target.minus(evaluate(space.plus(base, d + c)), center)
                            - error
                            for c in block.linear.T
                        ]
                    )
                ys.append(checked_matrix(mapped, len(y), block.linear.shape[1]) * scale)
        x, y = np.hstack(xs), np.hstack(ys)
    return Moments(mean=center, state_columns=x, output_columns=y)
