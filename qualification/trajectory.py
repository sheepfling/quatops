"""Vehicle truth in SI units, independent of sensors and estimation."""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy.spatial.transform import Rotation

__all__ = ["Trajectory", "Truth"]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Truth[P]:
    """End-of-interval truth with cumulative world specific impulse from time zero."""

    phase: P
    seconds: float
    phase_seconds: float
    dt: float
    position: np.ndarray
    velocity: np.ndarray
    attitude: Rotation
    acceleration: np.ndarray
    impulse: np.ndarray
    body_rate: np.ndarray | None = None


class Trajectory[P](Protocol):
    """Vehicle and scenario defining independent SI truth at requested epochs."""

    @property
    def initial_attitude(self) -> Rotation:
        """Body-to-world rotation before the first IMU interval."""
        ...

    def __call__(self, hz: int) -> Iterator[Truth[P]]:
        """Yield successive endpoints, including partial intervals at events."""
        ...
