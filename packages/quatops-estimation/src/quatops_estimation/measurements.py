"""Independent observations for local body-error navigation filters."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import ClassVar

import numpy as np

from quatops.python import hamilton

from ._filter import components, covariance, vector
from .eskf import Nominal

__all__ = ["GpsPosition", "MeasurementModel", "StarTracker", "WorldVelocity"]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class MeasurementModel(ABC):
    """One observation with additive noise independent of the prior.

    Supply a positive definite m×m covariance in residual coordinates.
    Set dimension for fixed-size sensors. Subclasses overriding __post_init__
    must call the base implementation to snapshot the noise model.
    """

    covariance: np.ndarray
    dimension: ClassVar[int | None] = None
    noise_factor: np.ndarray = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate and factor the noise once for all hypotheses."""
        r = np.asarray(self.covariance)
        if r.ndim != 2 or not len(r):
            raise ValueError("expected a nonempty measurement covariance")
        r = covariance(r, self.dimension if self.dimension is not None else len(r))
        try:
            factor = np.linalg.cholesky(r)
        except np.linalg.LinAlgError as exc:
            raise ValueError(
                "measurement covariance must be positive definite"
            ) from exc
        factor.flags.writeable = False
        object.__setattr__(self, "covariance", r)
        object.__setattr__(self, "noise_factor", factor)

    @property
    def linear(self) -> bool:
        """Use the exact local Jacobian for every algorithm when affine."""
        return False

    @abstractmethod
    def residual(self, point: Nominal) -> np.ndarray:
        """Return measured minus predicted as an m-vector in common coordinates."""

    def jacobian(self, point: Nominal) -> np.ndarray | None:
        """Return the predicted measurement derivative H or use local differences."""
        return None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class GpsPosition(MeasurementModel):
    """World antenna position in meters with world covariance in m².

    lever_arm points from the navigation origin to the antenna in body meters.
    """

    dimension: ClassVar[int] = 3
    position: hamilton.Vector
    lever_arm: hamilton.Vector = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        """Snapshot both positions and the noise covariance."""
        MeasurementModel.__post_init__(self)
        object.__setattr__(self, "position", components(vector(self.position)))
        object.__setattr__(self, "lever_arm", components(vector(self.lever_arm)))

    @property
    def linear(self) -> bool:
        """Whether the observation is affine in the prior error chart."""
        return self.lever_arm == (0.0, 0.0, 0.0)

    def residual(self, point: Nominal) -> np.ndarray:
        """Compare the fix to the antenna location at the observation epoch."""
        return np.subtract(self.position, point.position) - hamilton.rotate(
            point.attitude, self.lever_arm
        )

    def jacobian(self, point: Nominal) -> np.ndarray:
        """Include antenna displacement under a right attitude perturbation."""
        h = np.eye(3, point.dimension)
        h[:, 6:9] = -np.asarray(
            hamilton.to_rotation_matrix(point.attitude)
        ) @ hamilton.skew_matrix(self.lever_arm)
        return h


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class WorldVelocity(MeasurementModel):
    """World velocity of the navigation origin in m/s with covariance in (m/s)²."""

    dimension: ClassVar[int] = 3
    velocity: hamilton.Vector

    def __post_init__(self) -> None:
        """Snapshot the velocity and noise covariance."""
        MeasurementModel.__post_init__(self)
        object.__setattr__(self, "velocity", components(vector(self.velocity)))

    @property
    def linear(self) -> bool:
        """Whether the observation is affine in the prior error chart."""
        return True

    def residual(self, point: Nominal) -> np.ndarray:
        """Compare velocities along world axes."""
        return np.subtract(self.velocity, point.velocity)

    def jacobian(self, point: Nominal) -> np.ndarray:
        """Select world velocity coordinates."""
        return np.eye(3, point.dimension, k=3)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class StarTracker(MeasurementModel):
    """Hamilton wxyz body-to-world attitude with body tangent covariance in rad²."""

    dimension: ClassVar[int] = 3
    attitude: hamilton.Quaternion

    def __post_init__(self) -> None:
        """Normalize the attitude and snapshot the angular covariance."""
        MeasurementModel.__post_init__(self)
        object.__setattr__(self, "attitude", hamilton.normalize(self.attitude))

    @property
    def linear(self) -> bool:
        """Whether the observation is affine in the prior error chart."""
        return True

    def residual(self, point: Nominal) -> np.ndarray:
        """Express the shortest rotation in the predicted body chart."""
        return np.asarray(
            hamilton.boxminus(self.attitude, point.attitude, frame="body")
        )

    def jacobian(self, point: Nominal) -> np.ndarray:
        """Select local attitude error in the chart centered on the prior."""
        return np.eye(3, point.dimension, k=6)
