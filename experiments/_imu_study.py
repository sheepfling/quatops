"""Shared sensor parameters, initialization and independent study diagnostics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from imu_error_model import ImuModel
from scipy.spatial.transform import Rotation
from scipy.stats import chi2

from experiments.attitude_mekf import State
from quatops.python import hamilton

GYRO_DENSITY = 0.001
ACCEL_DENSITY = 0.015
BIAS_STD = 0.01
BIAS_WALK = 0.0002
ANGLE_STD = 0.02
FIELD_STD = 0.01
UP = np.array([0.0, 0.0, 9.81])
FIELD = np.array([0.8, 0.0, -0.6])


@dataclass(frozen=True)
class Consistency:
    """Mean squared normalized error with a two-sided 95% reference interval."""

    mean: float
    expected: int
    lower: float
    upper: float


@dataclass(frozen=True)
class Trial:
    nees: float
    accel_nis: float
    angle_squared: float
    bias_squared: float
    min_eigenvalue: float


def score(error: np.ndarray, covariance: np.ndarray) -> float:
    return float(error @ np.linalg.solve(covariance, error))


def summary(scores: list[float], dimension: int) -> Consistency:
    n = len(scores)
    return Consistency(
        mean=float(np.mean(scores)),
        expected=dimension,
        lower=float(chi2.ppf(0.025, n * dimension) / n),
        upper=float(chi2.ppf(0.975, n * dimension) / n),
    )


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
