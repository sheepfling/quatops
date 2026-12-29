"""Analytic no-slip road truth, independent of the estimator's bicycle predictor."""

from collections.abc import Iterator
from dataclasses import dataclass
from math import cos, isfinite, pi, sin, tan

import numpy as np
from scipy.spatial.transform import Rotation

from qualification.trajectory import Truth, sample_times

__all__ = ["Car", "Drive"]


@dataclass(frozen=True, slots=True, kw_only=True)
class Car:
    """Vehicle geometry referenced to the rear axle center."""

    wheelbase_m: float = 2.7

    def __post_init__(self) -> None:
        if not isfinite(self.wheelbase_m) or self.wheelbase_m <= 0:
            raise ValueError("wheelbase must be finite and positive")


@dataclass(frozen=True, slots=True, kw_only=True)
class Drive:
    """Constant speed and steering on level ground in a local z-up frame.

    The IMU and navigation origin are at the rear axle. A GPS antenna
    offset belongs to the sensor setup. Body x points forward and y left.
    Positive steering turns left for positive speed. Heading is measured from x.
    """

    vehicle: Car = Car()
    speed_m_s: float = 8.0
    steering_rad: float = 0.12
    heading_rad: float = 0.0
    duration_s: float = 10.0

    def __post_init__(self) -> None:
        if not all(
            isfinite(v)
            for v in (
                self.duration_s,
                self.speed_m_s,
                self.steering_rad,
                self.heading_rad,
            )
        ):
            raise ValueError("drive settings must be finite")
        if self.duration_s <= 0 or abs(self.steering_rad) >= pi / 2:
            raise ValueError(
                "expected positive duration and steering below 90 degrees in magnitude"
            )

    @property
    def initial_attitude(self) -> Rotation:
        """Start aligned with the commanded initial heading."""
        return Rotation.from_rotvec([0, 0, self.heading_rad])

    def __call__(self, hz: int) -> Iterator[Truth[str]]:
        """Sample the exact circular arc or straight line, including any final fraction."""
        speed = self.speed_m_s
        rate = speed * tan(self.steering_rad) / self.vehicle.wheelbase_m
        initial = self.initial_attitude.apply([speed, 0.0, 0.0])
        previous = initial
        start = 0.0
        for t in sample_times(self.duration_s, hz):
            dt = t - start
            half = rate * t / 2
            mid = self.heading_rad + half
            position = (
                speed * t * np.sinc(half / pi) * np.array([cos(mid), sin(mid), 0.0])
            )
            attitude = Rotation.from_rotvec([0, 0, self.heading_rad + rate * t])
            velocity = attitude.apply([speed, 0.0, 0.0])
            yield Truth(
                phase="drive",
                seconds=t,
                phase_seconds=t,
                dt=dt,
                position=position,
                velocity=velocity,
                attitude=attitude,
                acceleration=(velocity - previous) / dt,
                impulse=velocity - initial + np.array([0.0, 0.0, 9.81 * t]),
                body_rate=np.array([0.0, 0.0, rate]),
            )
            previous = velocity
            start = t
