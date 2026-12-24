"""Square-root inference in model-defined local coordinates."""

from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite, pi
from typing import get_args

import numpy as np

from ._filter import covariance, van_loan
from ._sigma import (
    Algorithm,
    condition_noise,
    qr_root,
    root,
)
from ._transform import (
    AttitudeSpace,
    Estimate,
    EuclideanSpace,
    Partition,
    Rule,
    StateSpace,
    checked_matrix,
    transform,
)

__all__ = [
    "AttitudeSpace",
    "ContinuousNoise",
    "Estimate",
    "EuclideanSpace",
    "Noise",
    "NoiseFactor",
    "Observation",
    "Partition",
    "ProcessModel",
    "Rule",
    "StateSpace",
    "Update",
    "predict",
    "project",
    "update",
]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class NoiseFactor:
    """Discrete additive error columns L, possibly rectangular, with Q = L Lᵀ."""

    columns: np.ndarray


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ContinuousNoise:
    """Frozen local dynamics F, driver map G and continuous spectral density Qc."""

    dynamics: np.ndarray
    driver: np.ndarray
    density: np.ndarray

    def discrete(self, dt: float) -> np.ndarray:
        """Integrate the noise contribution with the optional Van Loan extra."""
        f, g = self.dynamics, self.driver
        if (
            not isfinite(dt)
            or dt <= 0
            or f.ndim != 2
            or f.shape[0] != f.shape[1]
            or g.ndim != 2
            or g.shape[0] != len(f)
            or not g.shape[1]
        ):
            raise ValueError("invalid continuous dynamics or interval")
        for matrix in (f, g):
            if matrix.dtype.kind not in "iuf" or not np.isfinite(matrix).all():
                raise ValueError("expected finite real dynamics")
        q = g @ covariance(self.density, g.shape[1]) @ g.T
        return van_loan(np.zeros_like(q), f, q, dt)


type Noise[T, U] = Callable[[T, U, float], np.ndarray | NoiseFactor | ContinuousNoise]


class ProcessModel[T, U](ABC):
    """Deterministic dynamics for point type T and control type U."""

    @abstractmethod
    def propagate(self, point: T, control: U, dt: float) -> T:
        """Advance the point for dt seconds."""

    def partition(self, point: T) -> Partition | None:
        """Declare the dependencies for hybrid propagation."""
        return None

    def linear_response(
        self, point: T, control: U, dt: float, reference: T, directions: np.ndarray
    ) -> np.ndarray | None:
        """Map conditional columns to the output mean chart or use affine increments."""
        return None

    def jacobian(self, point: T, control: U, dt: float) -> np.ndarray | None:
        """Return a local EKF transition or request centered differences."""
        return None


class Observation[T](ABC):
    """An observation in fixed residual coordinates at the update epoch."""

    @abstractmethod
    def residual(self, point: T) -> np.ndarray:
        """Return the measured minus predicted vector."""

    @abstractmethod
    def noise(self, point: T) -> np.ndarray | NoiseFactor:
        """Return positive definite covariance or its lower Cholesky factor at the prior."""

    def jacobian(self, point: T) -> np.ndarray | None:
        """Return the predicted measurement derivative or use differences."""
        return None

    @property
    def linear(self) -> bool:
        """Whether the prediction is affine in the prior chart."""
        return False

    def linear_response(self, point: T, directions: np.ndarray) -> np.ndarray | None:
        """Map conditional columns to predicted observation increments or use differences."""
        return None

    def partition(self, point: T) -> Partition | None:
        """Declare the dependencies for hybrid observation."""
        return None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Update[T]:
    """Posterior and prior predictive diagnostics, including on rejection."""

    state: T
    accepted: bool
    innovation: np.ndarray
    innovation_covariance: np.ndarray
    nis: float
    log_likelihood: float

    def with_state[V](self, state: V) -> "Update[V]":
        """Carry the diagnostics across a change in posterior representation."""
        return Update(
            state=state,
            accepted=self.accepted,
            innovation=self.innovation,
            innovation_covariance=self.innovation_covariance,
            nis=self.nis,
            log_likelihood=self.log_likelihood,
        )


def project[T, V](
    prior: Estimate[T],
    *,
    function: Callable[[T], V],
    space: StateSpace[V],
    algorithm: Rule = "ekf",
    partition: Partition | None = None,
) -> Estimate[V]:
    """Project into another space, preserving the output covariance.

    Use a projection-specific partition for hybrid cubature.
    """
    moments = transform(prior, function, space, algorithm, partition, None)
    columns = moments.output_columns
    # Pad when the output dimension exceeds the available independent columns.
    if columns.shape[1] < len(columns):
        columns = np.pad(columns, ((0, 0), (0, len(columns) - columns.shape[1])))
    return Estimate(space=space, point=moments.mean, factor=qr_root(columns))


def predict[T, U](
    prior: Estimate[T],
    *,
    model: ProcessModel[T, U],
    control: U,
    dt: float,
    noise: Noise[T, U] | None = None,
    algorithm: Rule = "ekf",
) -> Estimate[T]:
    """Predict in the model's chart with independent noise evaluated once at the prior."""
    if not isfinite(dt) or dt <= 0:
        raise ValueError("expected positive finite dt")
    base = prior.point
    moments = transform(
        prior,
        lambda p: model.propagate(p, control, dt),
        prior.space,
        algorithm,
        model.partition(base) if algorithm == "hybrid" else None,
        model.jacobian(base, control, dt) if algorithm == "ekf" else None,
        lambda point, reference, directions: model.linear_response(
            point, control, dt, reference, directions
        ),
    )
    n = len(prior.factor)
    columns = moments.output_columns
    if len(columns) != n:
        raise ValueError("state dimension changed")
    if noise is not None:
        q = noise(base, control, dt)
        if isinstance(q, ContinuousNoise):
            q = q.discrete(dt)
        if isinstance(q, NoiseFactor) and q.columns.ndim != 2:
            raise ValueError("expected a matrix of noise columns")
        extra = (
            checked_matrix(q.columns, n, q.columns.shape[1])
            if isinstance(q, NoiseFactor)
            else root(covariance(q, n))
        )
        columns = np.hstack([columns, extra])
    return Estimate(space=prior.space, point=moments.mean, factor=qr_root(columns))


def update[T](
    prior: Estimate[T],
    measurement: Observation[T],
    *,
    algorithm: Rule = "ekf",
    max_nis: float | None = None,
) -> Update[Estimate[T]]:
    """Condition on one independent observation and transport all error rows."""
    if algorithm not in (*get_args(Algorithm.__value__), "hybrid"):
        raise ValueError("unknown filter algorithm")
    base = prior.point
    r = measurement.noise(base)
    if isinstance(r, NoiseFactor):
        factor = r.columns
        if (
            factor.ndim != 2
            or not len(factor)
            or factor.dtype.kind not in "iuf"
            or len(factor) != factor.shape[1]
            or np.any(np.triu(factor, 1))
            or np.any(np.diag(factor) <= 0)
        ):
            raise ValueError("expected positive lower measurement factor")
        checked_matrix(factor, len(factor), len(factor))
    else:
        if r.ndim != 2 or not len(r):
            raise ValueError("invalid measurement covariance")
        try:
            factor = np.linalg.cholesky(covariance(r, len(r)))
        except np.linalg.LinAlgError as exc:
            raise ValueError("measurement noise must be positive definite") from exc
    m = len(factor)

    def residual(point: T) -> np.ndarray:
        value = np.asarray(measurement.residual(point))
        if (
            value.shape != (m,)
            or value.dtype.kind not in "iuf"
            or not np.isfinite(value).all()
        ):
            raise ValueError("invalid measurement residual")
        return value.astype(float, copy=False)

    def response(
        point: T, reference: np.ndarray, directions: np.ndarray
    ) -> np.ndarray | None:
        mapped = measurement.linear_response(point, directions)
        return None if mapped is None else -mapped

    rule: Rule = "ekf" if measurement.linear else algorithm
    h = measurement.jacobian(base) if rule == "ekf" else None
    moments = transform(
        prior,
        residual,
        EuclideanSpace(),
        rule,
        measurement.partition(base) if rule == "hybrid" else None,
        None if h is None else -h,
        response,
    )
    innovation = moments.mean.copy()
    result = condition_noise(
        moments.state_columns, -moments.output_columns, innovation, factor, max_nis
    )
    posterior = prior
    if result.correction is not None:
        correction = result.correction
        delta = correction.delta
        reset = checked_matrix(prior.space.reset(base, delta), len(delta), len(delta))
        posterior = Estimate(
            space=prior.space,
            point=prior.space.plus(base, delta),
            factor=qr_root(reset @ correction.columns),
        )
    innovation_root = result.innovation_factor
    predictive = innovation_root @ innovation_root.T
    innovation.flags.writeable = predictive.flags.writeable = False
    return Update(
        state=posterior,
        accepted=result.correction is not None,
        innovation=innovation,
        innovation_covariance=predictive,
        nis=result.nis,
        log_likelihood=float(
            -0.5 * (result.nis + m * np.log(2 * pi))
            - np.log(np.diag(innovation_root)).sum()
        ),
    )
