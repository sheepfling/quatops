"""Controlled MEKF trials with independent, aligned gyro and aiding clocks."""

from __future__ import annotations

from argparse import ArgumentParser
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from json import dumps
from math import radians, sqrt
from statistics import median
from typing import Literal, get_args

import numpy as np
from imu_error_model import AxisConfig, ImuConfig, ImuModel
from numpy.random import SeedSequence, default_rng
from scipy.spatial.transform import Rotation
from scipy.stats import chi2

from qualification import _imu_study as study
from qualification._imu_study import Consistency
from quatops.python import hamilton
from quatops_estimation.mekf import Propagation, State, observe_vector, predict

__all__ = [
    "ConsistencyCheck",
    "Metric",
    "Motion",
    "Qualification",
    "Scenario",
    "VerticalUncertainty",
    "assess",
    "qualify",
]

type Motion = Literal["stationary", "constant", "tumbling", "aggressive"]


@dataclass(frozen=True)
class Scenario:
    """Regular clocks in Hz and duration in seconds. Optional middle-third aiding gaps."""

    seconds: int = 6
    gyro_hz: int = 50
    accel_hz: int = 10
    field_hz: int = 5
    motion: Motion = "constant"
    noise_scale: float = 1.0
    field_gap: bool = False
    accel_gap: bool = False

    def __post_init__(self) -> None:
        if any(
            type(v) is not int or v <= 0
            for v in (self.seconds, self.gyro_hz, self.accel_hz, self.field_hz)
        ):
            raise ValueError("duration and frequencies must be positive integers")
        if self.gyro_hz % self.accel_hz or self.gyro_hz % self.field_hz:
            raise ValueError("aiding rates must divide the gyro rate")
        if self.motion not in get_args(Motion.__value__):
            raise ValueError("unknown motion")
        if not np.isfinite(self.noise_scale) or self.noise_scale <= 0:
            raise ValueError("noise scale must be positive and finite")
        if self.seconds < 3 or self.seconds % 3:
            raise ValueError("duration must be a positive multiple of three seconds")
        if self.motion == "aggressive" and self.gyro_hz < 5:
            raise ValueError("aggressive turns require at least 5 Hz to avoid aliasing")

    def orientation(self, t: float) -> Rotation:
        """Sample a common continuous body-to-world trajectory at time t."""
        if self.motion == "stationary":
            return Rotation.identity()
        if self.motion == "constant":
            return Rotation.from_rotvec([0.35 * t, 0.2 * t, -0.4 * t])
        speed = 5.0 if self.motion == "aggressive" else 1.0
        return Rotation.from_euler(
            "ZYX", [speed * t, 0.6 * np.sin(1.3 * speed * t), -0.8 * speed * t]
        )


@dataclass(frozen=True)
class VerticalUncertainty:
    """Local standard deviations projected onto the estimated world vertical."""

    heading_rad: float
    gyro_bias_rad_s: float


@dataclass(frozen=True)
class _Sample:
    accel_updates: int
    field_updates: int
    terminal: study.Trial
    field_nis: float
    accel_lag: float | None
    field_lag: float | None
    convergence_s: float | None
    first_third: VerticalUncertainty
    second_third: VerticalUncertainty
    end: VerticalUncertainty


@dataclass(frozen=True)
class Qualification:
    """Ensemble metrics with per-trial update counts and averaged heading uncertainty."""

    scenario: Scenario
    method: Propagation
    seed: int
    trials: int
    accel_updates: int
    field_updates: int
    nees: Consistency
    accel_nis: Consistency
    field_nis: Consistency
    accel_lag_one: float | None
    field_lag_one: float | None
    attitude_rmse_rad: float
    bias_rmse_rad_s: float
    converged_trials: int
    median_convergence_s: float | None
    first_third: VerticalUncertainty
    second_third: VerticalUncertainty
    end: VerticalUncertainty


type Metric = Literal["nees", "accel_nis", "field_nis"]


@dataclass(frozen=True, slots=True, kw_only=True)
class ConsistencyCheck:
    """Two-sided chi-square test across independent terminal samples."""

    case: str
    metric: Metric
    p_value: float
    threshold: float

    @property
    def passed(self) -> bool:
        """Whether the mean is inside the simultaneous acceptance bounds."""
        return self.p_value >= self.threshold


def assess(reports: Mapping[str, Qualification]) -> list[ConsistencyCheck]:
    """Test mean NEES and both mean NIS values with 5% family-wise error.

    Use one terminal score per independent trial. Bonferroni correction
    allows the cases to use paired random streams.
    """
    if not reports:
        raise ValueError("expected at least one qualification report")
    checks = []
    for name, report in reports.items():
        metrics: dict[Metric, Consistency] = {
            "nees": report.nees,
            "accel_nis": report.accel_nis,
            "field_nis": report.field_nis,
        }
        for metric, score in metrics.items():
            total = report.trials * score.mean
            df = report.trials * score.expected
            p_value = 2 * min(chi2.cdf(total, df), chi2.sf(total, df))
            checks.append(
                ConsistencyCheck(
                    case=name,
                    metric=metric,
                    p_value=float(p_value),
                    threshold=0.05 / (len(reports) * len(metrics)),
                )
            )
    return checks


class _Innovations:
    """Stream pre-fit whitened residuals without keeping a trajectory."""

    def __init__(self) -> None:
        self.previous: np.ndarray | None = None
        self.count: int = 0
        self.pairs: int = 0
        self.product: float = 0.0

    def update(
        self, state: State, world: np.ndarray, body: np.ndarray, std: float
    ) -> State:
        innovation = study.vector_innovation(state, world, body, std)
        residual = np.linalg.solve(
            np.linalg.cholesky(innovation.covariance), innovation.residual
        )
        if self.previous is not None:
            self.pairs += 1
            self.product += float(self.previous @ residual)
        self.count += 1
        self.previous = residual
        return observe_vector(state, world=world, body=body, std=std)

    @property
    def nis(self) -> float:
        if self.previous is None:
            raise ValueError("no observations")
        return float(self.previous @ self.previous)

    @property
    def lag(self) -> float | None:
        return self.product / (3 * self.pairs) if self.pairs else None


def _vertical(state: State) -> VerticalUncertainty:
    vertical = np.asarray(
        hamilton.rotate(hamilton.conjugate(state.attitude), (0, 0, 1))
    )
    return VerticalUncertainty(
        heading_rad=sqrt(float(vertical @ state.covariance[:3, :3] @ vertical)),
        gyro_bias_rad_s=sqrt(float(vertical @ state.covariance[3:, 3:] @ vertical)),
    )


def _average(values: list[VerticalUncertainty]) -> VerticalUncertainty:
    return VerticalUncertainty(
        heading_rad=float(np.mean([v.heading_rad for v in values])),
        gyro_bias_rad_s=float(np.mean([v.gyro_bias_rad_s for v in values])),
    )


def _trial(case: Scenario, seed: SeedSequence, method: Propagation) -> _Sample:
    gyro_seed, accel_seed, field_seed, init_seed = seed.spawn(4)
    field_rng = default_rng(field_seed)
    density = study.GYRO_DENSITY * case.noise_scale
    walk = study.BIAS_WALK * case.noise_scale
    bias_std = study.BIAS_STD * case.noise_scale
    accel_density = study.ACCEL_DENSITY * case.noise_scale
    gyro = ImuModel(
        ImuConfig(
            gyroscope=AxisConfig(
                white_noise_density=density,
                turn_on_bias_std=bias_std,
                bias_std=walk,
            )
        ),
        rng=default_rng(gyro_seed),
    )
    accel = ImuModel(
        ImuConfig(accelerometer=AxisConfig(white_noise_density=accel_density)),
        rng=default_rng(accel_seed),
    )
    state = study.initial(
        hamilton.from_rotvec(default_rng(init_seed).normal(0, study.ANGLE_STD, 3)),
        bias_std=bias_std,
    )
    truth = case.orientation(0)
    for model in (gyro, accel):
        model.measure(0.0, np.zeros(3), truth.as_matrix())
    steps = case.seconds * case.gyro_hz
    accel_stride = case.gyro_hz // case.accel_hz
    field_stride = case.gyro_hz // case.field_hz
    acc = _Innovations()
    field = _Innovations()
    consecutive = 0
    converged = None
    checkpoints: dict[int, VerticalUncertainty] = {}
    third = steps // 3
    for i in range(steps):
        in_gap = third <= i < 2 * third
        if i % accel_stride == 0:
            # The IMU model labels each increment in the interval's start axes.
            stop = (i + accel_stride) / case.gyro_hz
            a = accel.measure(stop, study.UP * stop, case.orientation(stop).as_matrix())
            # Advance the simulator even when the observation is withheld.
            if case.accel_gap and in_gap:
                acc.previous = None
            else:
                state = acc.update(
                    state, study.UP, a.acceleration, accel_density / sqrt(a.dt)
                )
        if i % field_stride == 0:
            # Draw even during a gap to keep the recovery stream paired.
            reading = truth.inv().apply(study.FIELD) + field_rng.normal(
                0, study.FIELD_STD, 3
            )
            if case.field_gap and in_gap:
                field.previous = None
            else:
                state = field.update(state, study.FIELD, reading, study.FIELD_STD)
        t = (i + 1) / case.gyro_hz
        truth = case.orientation(t)
        sample = gyro.measure(t, np.zeros(3), truth.as_matrix())
        state = predict(
            state,
            sample.angular_rate,
            dt=sample.dt,
            gyro_std=density / sqrt(sample.dt),
            bias_walk_std=walk,
            method=method,
        )
        if (i + 1) % third == 0:
            checkpoints[(i + 1) // third] = _vertical(state)
        if converged is None:
            estimate = Rotation.from_quat(hamilton.to_xyzw(state.attitude))
            consecutive = (
                consecutive + 1
                if (estimate.inv() * truth).magnitude() < radians(1)
                else 0
            )
            if consecutive == case.gyro_hz:
                converged = t
    return _Sample(
        accel_updates=acc.count,
        field_updates=field.count,
        terminal=study.terminal(state, truth, gyro, acc.nis),
        field_nis=field.nis,
        accel_lag=acc.lag,
        field_lag=field.lag,
        convergence_s=converged,
        first_third=checkpoints[1],
        second_third=checkpoints[2],
        end=checkpoints[3],
    )


def qualify(
    case: Scenario, *, method: Propagation = "sola", seed: int = 47, trials: int = 10
) -> Qualification:
    """Estimate independent terminal consistency and temporal diagnostics."""
    if trials < 1:
        raise ValueError("trials must be positive")
    results = [
        _trial(case, child, method) for child in SeedSequence(seed).spawn(trials)
    ]
    accel_lags = [r.accel_lag for r in results if r.accel_lag is not None]
    field_lags = [r.field_lag for r in results if r.field_lag is not None]
    times = [r.convergence_s for r in results if r.convergence_s is not None]
    return Qualification(
        scenario=case,
        method=method,
        seed=seed,
        trials=trials,
        accel_updates=results[0].accel_updates,
        field_updates=results[0].field_updates,
        nees=study.summary([r.terminal.nees for r in results], 6),
        accel_nis=study.summary([r.terminal.accel_nis for r in results], 3),
        field_nis=study.summary([r.field_nis for r in results], 3),
        accel_lag_one=float(np.mean(accel_lags)) if accel_lags else None,
        field_lag_one=float(np.mean(field_lags)) if field_lags else None,
        attitude_rmse_rad=sqrt(np.mean([r.terminal.angle_squared for r in results])),
        bias_rmse_rad_s=sqrt(np.mean([r.terminal.bias_squared for r in results])),
        converged_trials=len(times),
        median_convergence_s=median(times) if times else None,
        first_third=_average([r.first_third for r in results]),
        second_third=_average([r.second_third for r in results]),
        end=_average([r.end for r in results]),
    )


def _suite(base: Scenario) -> dict[str, Scenario]:
    return {
        "constant": base,
        "stationary": replace(base, motion="stationary"),
        "tumbling": replace(base, motion="tumbling"),
        "aggressive": replace(base, motion="aggressive"),
        "quiet": replace(base, noise_scale=0.25),
        "noisy": replace(base, noise_scale=4.0),
        "low_rate": replace(base, gyro_hz=10),
        "high_rate": replace(base, gyro_hz=100),
        "field_gap": replace(base, field_gap=True),
        "accel_gap": replace(base, accel_gap=True),
        "aiding_gap": replace(base, accel_gap=True, field_gap=True),
        "stationary_gap": replace(base, motion="stationary", field_gap=True),
    }


def _main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=int, default=6)
    parser.add_argument("--seed", type=int, default=47)
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument(
        "--method", choices=get_args(Propagation.__value__), default="sola"
    )
    parser.add_argument("--case", choices=[*_suite(Scenario()), "all"], default="all")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Include simultaneous consistency tests and exit 1 on rejection.",
    )
    args = parser.parse_args()
    try:
        cases = _suite(Scenario(seconds=args.seconds))
        reports = {
            name: qualify(case, method=args.method, trials=args.trials, seed=args.seed)
            for name, case in cases.items()
            if args.case in (name, "all")
        }
    except ValueError as exc:
        parser.error(str(exc))
    data = {name: asdict(report) for name, report in reports.items()}
    if not args.check:
        print(dumps(data, allow_nan=False, indent=2))
        return
    checks = assess(reports)
    passed = all(check.passed for check in checks)
    print(
        dumps(
            {
                "passed": passed,
                "checks": [
                    asdict(check) | {"passed": check.passed} for check in checks
                ],
                "reports": data,
            },
            allow_nan=False,
            indent=2,
        )
    )
    if not passed:
        raise SystemExit(1)


if __name__ == "__main__":
    _main()
