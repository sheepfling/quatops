"""Vehicle truth in SI units, independent of sensors and estimation."""

from collections.abc import Iterator
from dataclasses import dataclass
from math import isfinite, ulp
from typing import Protocol

import numpy as np
from scipy.spatial.transform import Rotation

__all__ = ["Trajectory", "Truth", "sample_times"]


def sample_times(duration_s: float, hz: int) -> Iterator[float]:
    """Yield positive local timestamps, ending exactly once at the arc boundary.

    Keep a partial last interval. A tick within one float spacing of the
    endpoint represents that endpoint, even when duration_s * hz rounds up.
    """
    if not isfinite(duration_s) or duration_s <= 0 or hz <= 0:
        raise ValueError("expected positive finite duration and sampling rate")
    ticks = int(duration_s * hz)
    if ticks and duration_s - ticks / hz <= ulp(duration_s):
        ticks -= 1
    for i in range(1, ticks + 1):
        yield i / hz
    yield duration_s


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
