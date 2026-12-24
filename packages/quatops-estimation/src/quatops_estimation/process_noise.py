"""Continuous white driving noise for world-frame translation."""

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from typing import Literal, get_args

import numpy as np

from ._filter import covariance

__all__ = ["Driver", "ProcessNoise", "WhiteNoise"]

type Driver = Literal["CWCV", "CWCA", "CWCJ"]
type ProcessNoise = Callable[[float], np.ndarray]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class WhiteNoise:
    """Integrate a white velocity, acceleration or jerk spectral density.

    Supply a nonnegative scalar for isotropic noise or a symmetric positive
    semidefinite 3×3 world-axis spectral density matrix. Units are m²/s for
    CWCV, m²/s³ for CWCA and m²/s⁵ for CWCJ. The matrix is snapshotted.
    """

    driver: Driver
    spectral_density: float | np.ndarray

    def __post_init__(self) -> None:
        """Validate the driver and spectral density once at construction."""
        if self.driver not in get_args(Driver.__value__):
            raise ValueError("unknown white noise driver")
        density = self.spectral_density
        if isinstance(density, np.ndarray):
            object.__setattr__(self, "spectral_density", covariance(density, 3))
        elif not isfinite(density) or density < 0:
            raise ValueError("spectral density must be finite and nonnegative")

    def __call__(self, dt: float) -> np.ndarray:
        """Return discrete Q in 3D blocks ordered position, velocity, acceleration.

        CWCV returns the position block only. CWCA returns position and
        velocity. CWCJ returns all three, including all cross-covariances.
        """
        if not isfinite(dt) or dt <= 0:
            raise ValueError("dt must be finite and positive")
        density = self.spectral_density
        axes = density if isinstance(density, np.ndarray) else np.eye(3) * density
        if self.driver == "CWCV":
            return dt * axes
        if self.driver == "CWCA":
            kernel = [[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]]
        else:
            kernel = [
                [dt**5 / 20, dt**4 / 8, dt**3 / 6],
                [dt**4 / 8, dt**3 / 3, dt**2 / 2],
                [dt**3 / 6, dt**2 / 2, dt],
            ]
        return np.kron(kernel, axes)
