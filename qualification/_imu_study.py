"""Shared sensor parameters, initialization and independent study diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from imu_error_model import AxisConfig, ImuConfig, ImuModel
from numpy.random import Generator, SeedSequence, default_rng
from scipy.spatial.transform import Rotation

from quatops.python import hamilton
from quatops_estimation import eskf
from quatops_estimation.mekf import State

ACCEL_BIAS = 0.05
ACCEL_WALK = 0.001
POSITION_STD = 0.2
VELOCITY_STD = 0.05
RATE = np.array([0.35, 0.2, -0.4])
GYRO_DENSITY = 0.001
ACCEL_DENSITY = 0.015
BIAS_STD = 0.01
BIAS_WALK = 0.0002
ANGLE_STD = 0.02
FIELD_STD = 0.01
STATIC_ACCEL_STD = 0.04
UP = np.array([0.0, 0.0, 9.81])
FIELD = np.array([0.8, 0.0, -0.6])


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class References:
    force: np.ndarray
    field: np.ndarray

    @classmethod
    def sample(
        cls, truth: Rotation, rng: Generator, *, up: np.ndarray, field: np.ndarray
    ) -> References:
        return cls(
            force=truth.inv().apply(up) + rng.normal(scale=STATIC_ACCEL_STD, size=3),
            field=truth.inv().apply(field) + rng.normal(scale=FIELD_STD, size=3),
        )

    def align(self) -> hamilton.Quaternion:
        return hamilton.align_vectors(
            [self.force, self.field],
            [UP, FIELD],
            weights=[STATIC_ACCEL_STD**-2, FIELD_STD**-2],
        )


@dataclass(frozen=True)
class Trial:
    nees: float
    accel_nis: float
    angle_squared: float
    bias_squared: float
    min_eigenvalue: float


def score(error: np.ndarray, covariance: np.ndarray) -> float:
    return float(error @ np.linalg.solve(covariance, error))


def initial(q: hamilton.Quaternion, *, bias_std: float = BIAS_STD) -> State:
    return State(
        attitude=q,
        bias=(0.0, 0.0, 0.0),
        covariance=np.diag([ANGLE_STD**2] * 3 + [bias_std**2] * 3),
    )


def terminal(state: State, truth: Rotation, imu: ImuModel, nis: float) -> Trial:
    checkpoint = imu.snapshot()
    bias = np.asarray(checkpoint.gyroscope_turn_on_bias) + checkpoint.gyroscope_bias
    estimate = Rotation.from_quat(hamilton.to_xyzw(state.attitude))
    angle_error = (estimate.inv() * truth).as_rotvec()
    bias_error = bias - state.bias
    return Trial(
        nees=score(np.concatenate([angle_error, bias_error]), state.covariance),
        accel_nis=nis,
        angle_squared=float(angle_error @ angle_error),
        bias_squared=float(bias_error @ bias_error),
        min_eigenvalue=float(np.linalg.eigvalsh(state.covariance)[0]),
    )


@dataclass(frozen=True, eq=False)
class Innovation:
    residual: np.ndarray
    covariance: np.ndarray


def vector_innovation(
    state: State, world: np.ndarray, body: np.ndarray, std: float
) -> Innovation:
    """Evaluate the pre-fit vector residual independently of the Kalman update."""
    v = np.asarray(hamilton.rotate(hamilton.conjugate(state.attitude), world))
    h = np.asarray(hamilton.skew_matrix(v))
    return Innovation(
        residual=body - v,
        covariance=h @ state.covariance[:3, :3] @ h.T + std**2 * np.eye(3),
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class OutputScale:
    """Counts per SI unit for each simulated IMU channel."""

    accel: float
    gyro: float

    @classmethod
    def from_config(cls, cfg: ImuConfig) -> OutputScale:
        accel = cfg.accelerometer.output_scale * cfg.output_scale_accelerometer
        gyro = cfg.gyroscope.output_scale * cfg.output_scale_gyroscope
        if not accel or not gyro:
            raise ValueError("profile output scales must be nonzero")
        return cls(accel=accel, gyro=gyro)


def navigation_imu(imu_seed: SeedSequence) -> ImuModel:
    return ImuModel(
        ImuConfig(
            accelerometer=AxisConfig(
                white_noise_density=ACCEL_DENSITY,
                turn_on_bias_std=ACCEL_BIAS,
                bias_std=ACCEL_WALK,
            ),
            gyroscope=AxisConfig(
                white_noise_density=GYRO_DENSITY,
                turn_on_bias_std=BIAS_STD,
                bias_std=BIAS_WALK,
            ),
        ),
        rng=default_rng(imu_seed),
    )


def navigation_initial(
    initial: Generator, *, velocity: np.ndarray | None = None
) -> eskf.State:
    sigma = np.repeat([POSITION_STD, VELOCITY_STD, ANGLE_STD, ACCEL_BIAS, BIAS_STD], 3)
    return eskf.State(
        position=tuple(initial.normal(0, POSITION_STD, 3)),
        velocity=tuple(
            initial.normal(0 if velocity is None else velocity, VELOCITY_STD, 3)
        ),
        attitude=hamilton.from_rotvec(initial.normal(0, ANGLE_STD, 3)),
        accel_bias=(0.0, 0.0, 0.0),
        gyro_bias=(0.0, 0.0, 0.0),
        covariance=np.diag(sigma**2),
    )
