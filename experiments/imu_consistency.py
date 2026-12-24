"""Seeded IMU Monte Carlo study of local attitude and gyro-bias consistency."""

from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import asdict, dataclass
from json import dumps
from math import sqrt

import numpy as np
from imu_error_model import AxisConfig, ImuConfig, ImuModel
from numpy.random import SeedSequence, default_rng
from scipy.linalg import expm
from scipy.spatial.transform import Rotation
from scipy.stats import chi2

from experiments.attitude_mekf import State, observe_vector, predict
from quatops.python import hamilton

__all__ = ["Consistency", "CovarianceComparison", "Report", "compare_covariance", "run"]

_DT = 0.02
_GYRO_DENSITY = 0.001
_ACCEL_DENSITY = 0.015
_BIAS_STD = 0.01
_BIAS_WALK = 0.0002
_ANGLE_STD = 0.02
_FIELD_STD = 0.01
_UP = np.array([0.0, 0.0, 9.81])
_FIELD = np.array([0.8, 0.0, -0.6])
_CONFIG = ImuConfig(
    accelerometer=AxisConfig(white_noise_density=_ACCEL_DENSITY),
    gyroscope=AxisConfig(
        white_noise_density=_GYRO_DENSITY,
        turn_on_bias_std=_BIAS_STD,
        bias_std=_BIAS_WALK,
    ),
)


@dataclass(frozen=True)
class Consistency:
    """Mean squared normalized error with a two-sided 95% reference interval."""

    mean: float
    expected: int
    lower: float
    upper: float


@dataclass(frozen=True)
class CovarianceComparison:
    """Relative Frobenius error after one second at a fixed body rate."""

    dt: float
    relative_error: float


@dataclass(frozen=True)
class Report:
    """One independent terminal sample per run for each consistency metric."""

    seed: int
    trials: int
    steps: int
    dt: float
    nees: Consistency
    accel_nis: Consistency
    attitude_rmse_rad: float
    bias_rmse_rad_s: float
    covariance_comparison: list[CovarianceComparison]


@dataclass(frozen=True)
class _Trial:
    nees: float
    accel_nis: float
    angle_squared: float
    bias_squared: float


def _score(error: np.ndarray, covariance: np.ndarray) -> float:
    return float(error @ np.linalg.solve(covariance, error))


def _summary(scores: list[float], dimension: int) -> Consistency:
    n = len(scores)
    return Consistency(
        mean=float(np.mean(scores)),
        expected=dimension,
        lower=float(chi2.ppf(0.025, n * dimension) / n),
        upper=float(chi2.ppf(0.975, n * dimension) / n),
    )


def _initial(q: hamilton.Quaternion) -> State:
    return State(
        attitude=q,
        bias=(0.0, 0.0, 0.0),
        covariance=np.diag([_ANGLE_STD**2] * 3 + [_BIAS_STD**2] * 3),
    )


def _trial(seed: SeedSequence, steps: int) -> _Trial:
    imu_seed, attitude_seed, field_seed = seed.spawn(3)
    imu = ImuModel(_CONFIG, rng=default_rng(imu_seed))
    field_rng = default_rng(field_seed)
    state = _initial(
        hamilton.from_rotvec(default_rng(attitude_seed).normal(0, _ANGLE_STD, 3))
    )
    truth = Rotation.identity()
    # Fixed position. Integrate specific force without gravity for the model.
    imu.measure(0.0, np.zeros(3), truth.as_matrix())
    nis = None
    for i in range(steps):
        t = (i + 1) * _DT
        rate = np.array([0.35, 0.2 * np.sin(i * _DT), -0.4])
        end = truth * Rotation.from_rotvec(rate * _DT)
        sample = imu.measure(t, _UP * t, end.as_matrix())
        # Both channels use the axes at the start of the interval.
        accel_std = _ACCEL_DENSITY / sqrt(sample.dt)
        if i == steps - 1:
            # Score the last accelerometer innovation BEFORE assimilating it.
            v = np.asarray(hamilton.rotate(hamilton.conjugate(state.attitude), _UP))
            h = np.asarray(hamilton.skew_matrix(v))
            s = h @ state.covariance[:3, :3] @ h.T + accel_std**2 * np.eye(3)
            nis = _score(sample.acceleration - v, s)
        state = observe_vector(
            state, world=_UP, body=sample.acceleration, std=accel_std
        )
        if i % 5 == 0:
            field = truth.inv().apply(_FIELD) + field_rng.normal(0, _FIELD_STD, 3)
            state = observe_vector(state, world=_FIELD, body=field, std=_FIELD_STD)
        state = predict(
            state,
            sample.angular_rate,
            dt=sample.dt,
            gyro_std=_GYRO_DENSITY / sqrt(sample.dt),
            bias_walk_std=_BIAS_WALK,
        )
        truth = end

    # The checkpoint is ground truth for evaluation only, never a filter input.
    if nis is None:
        raise ValueError("at least one interval is required")
    checkpoint = imu.snapshot()
    bias = np.asarray(checkpoint.gyroscope_turn_on_bias) + checkpoint.gyroscope_bias
    estimate = Rotation.from_quat(hamilton.to_xyzw(state.attitude))
    angle_error = (estimate.inv() * truth).as_rotvec()
    bias_error = bias - state.bias
    return _Trial(
        nees=_score(np.concatenate([angle_error, bias_error]), state.covariance),
        accel_nis=nis,
        angle_squared=float(angle_error @ angle_error),
        bias_squared=float(bias_error @ bias_error),
    )


def run(*, seed: int = 47, trials: int = 100, steps: int = 100) -> Report:
    """Run independent synthetic turns with white noise and wandering gyro bias."""
    if trials < 1 or steps < 1 or seed < 0:
        raise ValueError("trials and steps must be positive and seed nonnegative")
    results = [_trial(child, steps) for child in SeedSequence(seed).spawn(trials)]
    return Report(
        seed=seed,
        trials=trials,
        steps=steps,
        dt=_DT,
        nees=_summary([r.nees for r in results], 6),
        accel_nis=_summary([r.accel_nis for r in results], 3),
        attitude_rmse_rad=sqrt(np.mean([r.angle_squared for r in results])),
        bias_rmse_rad_s=sqrt(np.mean([r.bias_squared for r in results])),
        covariance_comparison=compare_covariance(),
    )


def _continuous_covariance(
    rate: np.ndarray, dt: float, prior: np.ndarray
) -> np.ndarray:
    """Van Loan reference for the frozen linearized continuous error dynamics."""
    f = np.zeros((6, 6))
    f[:3, :3] = -np.asarray(hamilton.skew_matrix(rate))
    f[:3, 3:] = -np.eye(3)
    q = np.diag([_GYRO_DENSITY**2] * 3 + [_BIAS_WALK**2] * 3)
    block = expm(dt * np.block([[f, q], [np.zeros_like(f), -f.T]]))
    phi = block[:6, :6]
    return phi @ prior @ phi.T + block[:6, 6:] @ phi.T


def compare_covariance() -> list[CovarianceComparison]:
    """Compare the actual prediction with constant-rate continuous propagation."""
    rate = np.array([0.35, 0.2, -0.4])
    initial = _initial((1, 0, 0, 0))
    reference = _continuous_covariance(rate, 1.0, initial.covariance)
    comparisons = []
    for hz in (10, 50, 100, 200):
        dt = 1.0 / hz
        state = initial
        for _ in range(hz):
            state = predict(
                state,
                rate,
                dt=dt,
                gyro_std=_GYRO_DENSITY / sqrt(dt),
                bias_walk_std=_BIAS_WALK,
            )
        relative = np.linalg.norm(state.covariance - reference) / np.linalg.norm(
            reference
        )
        comparisons.append(CovarianceComparison(dt=dt, relative_error=float(relative)))
    return comparisons


def _main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=47)
    args = parser.parse_args()
    try:
        report = run(seed=args.seed, trials=args.trials, steps=args.steps)
    except ValueError as exc:
        parser.error(str(exc))
    print(dumps(asdict(report), indent=2, allow_nan=False))


if __name__ == "__main__":
    _main()
