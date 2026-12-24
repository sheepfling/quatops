"""Seeded IMU Monte Carlo study of local attitude and gyro-bias consistency."""

from __future__ import annotations

from argparse import ArgumentParser
from dataclasses import asdict, dataclass
from json import dumps
from math import isfinite, sqrt
from statistics import median
from timeit import Timer
from typing import get_args

import numpy as np
from imu_error_model import AxisConfig, ImuConfig, ImuModel
from numpy.random import SeedSequence, default_rng
from scipy.spatial.transform import Rotation

from qualification import _imu_study as study
from qualification._imu_study import Consistency
from quatops.python import hamilton
from quatops_estimation.mekf import Propagation, State, observe_vector, predict

__all__ = ["Consistency", "CovarianceComparison", "Report", "compare_covariance", "run"]

_DT = 0.02
_CONFIG = ImuConfig(
    accelerometer=AxisConfig(white_noise_density=study.ACCEL_DENSITY),
    gyroscope=AxisConfig(
        white_noise_density=study.GYRO_DENSITY,
        turn_on_bias_std=study.BIAS_STD,
        bias_std=study.BIAS_WALK,
    ),
)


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
    method: Propagation
    rate_scale: float
    jitter: float
    min_terminal_eigenvalue: float
    nees: Consistency
    accel_nis: Consistency
    attitude_rmse_rad: float
    bias_rmse_rad_s: float
    covariance_comparison: list[CovarianceComparison]


def _trial(
    seed: SeedSequence,
    *,
    steps: int,
    dt: float,
    rate_scale: float,
    jitter: float,
    method: Propagation,
) -> study.Trial:
    imu_seed, attitude_seed, field_seed, clock_seed = seed.spawn(4)
    clock = default_rng(clock_seed)
    imu = ImuModel(_CONFIG, rng=default_rng(imu_seed))
    field_rng = default_rng(field_seed)
    state = study.initial(
        hamilton.from_rotvec(default_rng(attitude_seed).normal(0, study.ANGLE_STD, 3))
    )
    truth = Rotation.identity()
    # Fixed position. Integrate specific force without gravity for the model.
    imu.measure(0.0, np.zeros(3), truth.as_matrix())
    nis = None
    t = 0.0
    for i in range(steps):
        interval = dt * (1 + clock.uniform(-jitter, jitter)) if jitter else dt
        rate = rate_scale * np.array([0.35, 0.2 * np.sin(t), -0.4])
        end = truth * Rotation.from_rotvec(rate * interval)
        t = t + interval if jitter else (i + 1) * dt
        sample = imu.measure(t, study.UP * t, end.as_matrix())
        # Both channels use the axes at the start of the interval.
        accel_std = study.ACCEL_DENSITY / sqrt(sample.dt)
        if i == steps - 1:
            # Score the last accelerometer innovation BEFORE assimilating it.
            innovation = study.vector_innovation(
                state, study.UP, sample.acceleration, accel_std
            )
            nis = study.score(innovation.residual, innovation.covariance)
        state = observe_vector(
            state, world=study.UP, body=sample.acceleration, std=accel_std
        )
        if i % 5 == 0:
            field = truth.inv().apply(study.FIELD) + field_rng.normal(
                0, study.FIELD_STD, 3
            )
            state = observe_vector(
                state, world=study.FIELD, body=field, std=study.FIELD_STD
            )
        state = predict(
            state,
            sample.angular_rate,
            dt=sample.dt,
            gyro_std=study.GYRO_DENSITY / sqrt(sample.dt),
            bias_walk_std=study.BIAS_WALK,
            method=method,
        )
        truth = end

    # The checkpoint is ground truth for evaluation only, never a filter input.
    if nis is None:
        raise ValueError("at least one interval is required")
    return study.terminal(state, truth, imu, nis)


def run(
    *,
    seed: int = 47,
    trials: int = 100,
    steps: int = 100,
    method: Propagation = "sola",
    dt: float = _DT,
    rate_scale: float = 1.0,
    jitter: float = 0.0,
) -> Report:
    """Run independent synthetic turns with white noise and wandering gyro bias."""
    if trials < 1 or steps < 1 or seed < 0:
        raise ValueError("trials and steps must be positive and seed nonnegative")
    if not isfinite(dt) or dt <= 0 or not 0 <= jitter < 1:
        raise ValueError("dt must be positive and finite and jitter must be in [0, 1)")
    if not isfinite(rate_scale) or rate_scale < 0:
        raise ValueError("rate_scale must be finite and nonnegative")
    # Avoid aliasing when recovering the gyro increment from endpoint poses.
    if rate_scale * sqrt(0.35**2 + 0.2**2 + 0.4**2) * dt * (1 + jitter) >= np.pi:
        raise ValueError("maximum rotation per sample must be below pi")
    results = [
        _trial(
            child,
            steps=steps,
            dt=dt,
            rate_scale=rate_scale,
            jitter=jitter,
            method=method,
        )
        for child in SeedSequence(seed).spawn(trials)
    ]
    return Report(
        seed=seed,
        trials=trials,
        steps=steps,
        dt=dt,
        method=method,
        rate_scale=rate_scale,
        jitter=jitter,
        min_terminal_eigenvalue=min(r.min_eigenvalue for r in results),
        nees=study.summary([r.nees for r in results], 6),
        accel_nis=study.summary([r.accel_nis for r in results], 3),
        attitude_rmse_rad=sqrt(np.mean([r.angle_squared for r in results])),
        bias_rmse_rad_s=sqrt(np.mean([r.bias_squared for r in results])),
        covariance_comparison=compare_covariance(method=method),
    )


def _fixed_step(state: State, dt: float, method: Propagation) -> State:
    return predict(
        state,
        (0.35, 0.2, -0.4),
        dt=dt,
        gyro_std=study.GYRO_DENSITY / sqrt(dt),
        bias_walk_std=study.BIAS_WALK,
        method=method,
    )


def compare_covariance(*, method: Propagation = "sola") -> list[CovarianceComparison]:
    """Compare repeated predictions with one frozen one-second Van Loan step."""
    initial = study.initial((1, 0, 0, 0))
    reference = _fixed_step(initial, 1.0, "van_loan").covariance
    comparisons = []
    for hz in (10, 50, 100, 200):
        dt = 1.0 / hz
        state = initial
        for _ in range(hz):
            state = _fixed_step(state, dt, method)
        relative = np.linalg.norm(state.covariance - reference) / np.linalg.norm(
            reference
        )
        comparisons.append(CovarianceComparison(dt=dt, relative_error=float(relative)))
    return comparisons


@dataclass(frozen=True)
class _Timing:
    first_prediction_s: float
    prediction_us: float


def _prediction_timing(method: Propagation, dt: float) -> _Timing:
    """Measure first and warmed predictions before simulation uses this method."""
    state = study.initial((1, 0, 0, 0))
    timer = Timer(lambda: _fixed_step(state, dt, method))
    first = timer.timeit(number=1)
    timer.timeit(number=10)
    count = 300
    warm = median(timer.repeat(repeat=7, number=count)) * 1e6 / count
    return _Timing(first_prediction_s=first, prediction_us=warm)


def _main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=47)
    methods = get_args(Propagation.__value__)
    parser.add_argument("--method", choices=(*methods, "both", "all"), default="sola")
    parser.add_argument(
        "--include-numba",
        action="store_true",
        help="add the optional compiled closed form to --method all",
    )
    parser.add_argument(
        "--dt", type=float, default=_DT, help="nominal interval in seconds"
    )
    parser.add_argument("--rate-scale", type=float, default=1.0)
    parser.add_argument(
        "--jitter",
        type=float,
        default=0.0,
        help="uniform fractional interval variation",
    )
    parser.add_argument(
        "--timing", action="store_true", help="include median warm prediction time"
    )
    args = parser.parse_args()
    if args.include_numba and args.method != "all":
        parser.error("--include-numba requires --method all")
    selected: tuple[Propagation, ...]
    if args.method == "all":
        selected = tuple(m for m in methods if m != "numba" or args.include_numba)
    elif args.method == "both":
        selected = ("sola", "van_loan")
    else:
        selected = (args.method,)
    reports = {}
    for method in selected:
        try:
            timing = _prediction_timing(method, args.dt) if args.timing else None
            report = run(
                seed=args.seed,
                trials=args.trials,
                steps=args.steps,
                method=method,
                dt=args.dt,
                rate_scale=args.rate_scale,
                jitter=args.jitter,
            )
        except (ValueError, ModuleNotFoundError, RuntimeError) as exc:
            parser.error(str(exc))
        reports[method] = asdict(report)
        if timing is not None:
            reports[method].update(asdict(timing))
    print(
        dumps(
            reports if len(selected) > 1 else reports[args.method],
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    _main()
