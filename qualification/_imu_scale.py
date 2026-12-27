"""IMU output units shared by simulation studies."""

from dataclasses import dataclass
from typing import Self

from imu_error_model import ImuConfig


@dataclass(frozen=True, slots=True, kw_only=True)
class OutputScale:
    """Counts per SI unit for each simulated IMU channel."""

    accel: float
    gyro: float

    @classmethod
    def from_config(cls, cfg: ImuConfig) -> Self:
        accel = cfg.accelerometer.output_scale * cfg.output_scale_accelerometer
        gyro = cfg.gyroscope.output_scale * cfg.output_scale_gyroscope
        if not accel or not gyro:
            raise ValueError("profile output scales must be nonzero")
        return cls(accel=accel, gyro=gyro)
