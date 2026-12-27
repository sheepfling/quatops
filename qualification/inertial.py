"""Measurement-only strapdown navigation for qualification scenarios."""

from collections.abc import Callable
from dataclasses import dataclass
from math import sqrt

import numpy as np

from qualification import _imu_study as imu
from qualification.experiment import Inputs
from quatops_estimation import eskf

__all__ = ["Inertial"]


@dataclass(frozen=True, slots=True, kw_only=True)
class Inertial:
    """Joint ESKF assumptions independent of the simulated instrument and vehicle."""

    gravity: Callable[[np.ndarray], np.ndarray]
    accel_density: float = imu.ACCEL_DENSITY
    gyro_density: float = imu.GYRO_DENSITY
    accel_walk: float = imu.ACCEL_WALK
    gyro_walk: float = imu.BIAS_WALK
    position_std: float = 3.0
    velocity_std: float = 0.15
    star_std: float = 0.005

    def model(self, state: eskf.State, reading: Inputs) -> eskf.SpecificForce:
        """Approximate mid-interval gravity using only the prior estimate."""
        mid = np.asarray(state.position) + 0.5 * reading.dt * np.asarray(state.velocity)
        return eskf.SpecificForce(
            accel=tuple(reading.force),
            gravity=tuple(self.gravity(mid)),
            accel_std=self.accel_density / sqrt(reading.dt),
        )

    def __call__(self, state: eskf.State, reading: Inputs) -> eskf.State:
        """Predict once per IMU interval, then consume available endpoint fixes."""
        model = self.model(state, reading)
        state = eskf.predict(
            state,
            gyro=reading.gyro,
            accel=model.accel,
            gravity=model.gravity,
            dt=reading.dt,
            accel_std=model.accel_std,
            gyro_std=self.gyro_density / sqrt(reading.dt),
            accel_walk_std=self.accel_walk,
            gyro_walk_std=self.gyro_walk,
        )
        if reading.fix is not None:
            state = eskf.observe_position(
                state, reading.fix.position, std=self.position_std
            )
            state = eskf.observe_velocity(
                state, reading.fix.velocity, std=self.velocity_std
            )
        if reading.star is not None:
            state = eskf.observe_attitude(state, reading.star, std=self.star_std)
        return state
