"""Seeded fixed-gravity inertial study with independent position and velocity aiding."""

from argparse import ArgumentParser
from dataclasses import asdict, dataclass
from json import dumps
from math import isfinite, sqrt
from typing import Literal, get_args

import numpy as np
from imu_error_model import AxisConfig, ImuConfig, ImuModel
from numpy.random import SeedSequence, default_rng
from scipy.spatial.transform import Rotation

from qualification import _imu_study as study
from qualification._imu_study import Consistency
from quatops.python import hamilton
from quatops_estimation import eskf

__all__ = ["Drift", "Motion", "Qualification", "Scenario", "qualify"]

type Motion = Literal["constant", "ramp"]

_ACCEL_BIAS = 0.05
_ACCEL_WALK = 0.001
_POSITION_STD = 0.2
_VELOCITY_STD = 0.05
_HZ = 25
_ACCELERATION = np.array([0.8, -0.3, 0.2])
_RATE = np.array([0.35, 0.2, -0.4])


@dataclass(frozen=True, slots=True, kw_only=True)
class Scenario:
    """Run a centered position/velocity outage with optional acceleration aiding."""

    seconds: int = 4
    outage_seconds: int = 0
    motion: Motion = "constant"
    prior_std: float | None = None

    def __post_init__(self) -> None:
        if type(self.seconds) is not int or self.seconds < 1:
            raise ValueError("seconds must be a positive integer")
        if (
            type(self.outage_seconds) is not int
            or not 0 <= self.outage_seconds < self.seconds
        ):
            raise ValueError(
                "outage must be a nonnegative whole number shorter than the run"
            )
        if self.motion not in get_args(Motion.__value__):
            raise ValueError("unknown motion")
        if self.prior_std is not None and (
            not isfinite(self.prior_std) or self.prior_std < 0
        ):
            raise ValueError("prior std must be finite and nonnegative")


@dataclass(frozen=True, slots=True, kw_only=True)
class Drift:
    """Ensemble errors and predicted RMS position uncertainty at a checkpoint."""

    time_s: float
    position_rmse_m: float
    velocity_rmse_m_s: float
    position_rms_sigma_m: float


@dataclass(frozen=True, slots=True, kw_only=True)
class _Checkpoint:
    position_squared: float
    velocity_squared: float
    position_variance: float


@dataclass(frozen=True, slots=True, kw_only=True)
class Qualification:
    """Final post-update errors and last pre-update scores across independent trials."""

    scenario: Scenario
    checkpoints: list[Drift]
    method: eskf.Propagation
    seed: int
    trials: int
    nees: Consistency
    position_nis: Consistency
    velocity_nis: Consistency
    position_rmse_m: float
    velocity_rmse_m_s: float
    attitude_rmse_rad: float
    accel_bias_rmse_m_s2: float
    gyro_bias_rmse_rad_s: float


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class _Sample:
    nees: float
    position_nis: float
    velocity_nis: float
    error: np.ndarray
    checkpoints: dict[int, _Checkpoint]


def _trial(seed: SeedSequence, method: eskf.Propagation, case: Scenario) -> _Sample:
    imu_seed, initial_seed, aiding_seed, prior_seed = seed.spawn(4)
    prior_rng = default_rng(prior_seed)
    initial = default_rng(initial_seed)
    aiding = default_rng(aiding_seed)
    imu = ImuModel(
        ImuConfig(
            accelerometer=AxisConfig(
                white_noise_density=study.ACCEL_DENSITY,
                turn_on_bias_std=_ACCEL_BIAS,
                bias_std=_ACCEL_WALK,
            ),
            gyroscope=AxisConfig(
                white_noise_density=study.GYRO_DENSITY,
                turn_on_bias_std=study.BIAS_STD,
                bias_std=study.BIAS_WALK,
            ),
        ),
        rng=default_rng(imu_seed),
    )
    sigma = np.repeat(
        [_POSITION_STD, _VELOCITY_STD, study.ANGLE_STD, _ACCEL_BIAS, study.BIAS_STD], 3
    )
    state = eskf.State(
        position=tuple(initial.normal(0, _POSITION_STD, 3)),
        velocity=tuple(initial.normal(0, _VELOCITY_STD, 3)),
        attitude=hamilton.from_rotvec(initial.normal(0, study.ANGLE_STD, 3)),
        accel_bias=(0.0, 0.0, 0.0),
        gyro_bias=(0.0, 0.0, 0.0),
        covariance=np.diag(sigma**2),
    )
    truth = Rotation.identity()
    position = np.zeros(3)
    velocity = np.zeros(3)
    imu.measure(0.0, velocity, truth.as_matrix())
    position_nis = velocity_nis = None
    steps = case.seconds * _HZ
    start = (case.seconds - case.outage_seconds) * _HZ // 2
    end = start + case.outage_seconds * _HZ
    checkpoints = {}
    acceleration = _ACCELERATION
    for i in range(1, steps + 1):
        t = i / _HZ
        truth = Rotation.from_rotvec(t * _RATE)
        if case.motion == "constant":
            jerk = np.zeros(3)
            position = 0.5 * t**2 * _ACCELERATION
            velocity = t * _ACCELERATION
        else:
            # A triangular acceleration profile with a four-second period.
            sign = 1 if (i - 1) % (4 * _HZ) < 2 * _HZ else -1
            jerk = -sign * _ACCELERATION
            position = (
                position
                + velocity / _HZ
                + acceleration / (2 * _HZ**2)
                + jerk / (6 * _HZ**3)
            )
            velocity = velocity + acceleration / _HZ + jerk / (2 * _HZ**2)
        prior = None
        if case.prior_std is not None:
            prior = eskf.AccelerationPrior(
                acceleration=tuple(
                    acceleration + prior_rng.normal(0, case.prior_std, 3)
                ),
                std=case.prior_std,
                jerk=(float(jerk[0]), float(jerk[1]), float(jerk[2])),
            )
        acceleration = acceleration + jerk / _HZ
        # The model differences gravity-free velocity in the starting body axes.
        sample = imu.measure(t, velocity + t * study.UP, truth.as_matrix())
        state = eskf.predict(
            state,
            accel=sample.acceleration,
            gyro=sample.angular_rate,
            gravity=-study.UP,
            dt=sample.dt,
            accel_std=study.ACCEL_DENSITY / sqrt(sample.dt),
            gyro_std=study.GYRO_DENSITY / sqrt(sample.dt),
            accel_walk_std=_ACCEL_WALK,
            gyro_walk_std=study.BIAS_WALK,
            method=method,
            prior=prior,
        )
        outage = start < i <= end
        if i % _HZ == 0:
            p = position + aiding.normal(0, _POSITION_STD, 3)
            if i == steps:
                position_nis = study.score(
                    p - state.position,
                    state.covariance[:3, :3] + _POSITION_STD**2 * np.eye(3),
                )
            if not outage:
                state = eskf.observe_position(state, p, std=_POSITION_STD)
        if i % (_HZ // 5) == 0:
            v = velocity + aiding.normal(0, _VELOCITY_STD, 3)
            if i == steps:
                velocity_nis = study.score(
                    v - state.velocity,
                    state.covariance[3:6, 3:6] + _VELOCITY_STD**2 * np.eye(3),
                )
            if not outage:
                state = eskf.observe_velocity(state, v, std=_VELOCITY_STD)
        if i in (start, end, steps):
            dp = position - state.position
            dv = velocity - state.velocity
            checkpoints[i] = _Checkpoint(
                position_squared=float(dp @ dp),
                velocity_squared=float(dv @ dv),
                position_variance=float(np.trace(state.covariance[:3, :3])),
            )
    if position_nis is None or velocity_nis is None:
        raise ValueError("both aiding clocks must align at the terminal sample")
    snapshot = imu.snapshot()
    estimate = Rotation.from_quat(hamilton.to_xyzw(state.attitude))
    error = np.concatenate(
        [
            position - state.position,
            velocity - state.velocity,
            (estimate.inv() * truth).as_rotvec(),
            np.asarray(snapshot.accelerometer_turn_on_bias)
            + snapshot.accelerometer_bias
            - state.accel_bias,
            np.asarray(snapshot.gyroscope_turn_on_bias)
            + snapshot.gyroscope_bias
            - state.gyro_bias,
        ]
    )
    return _Sample(
        nees=study.score(error, state.covariance),
        position_nis=position_nis,
        velocity_nis=velocity_nis,
        error=error,
        checkpoints=checkpoints,
    )


def qualify(
    *,
    method: eskf.Propagation = "sola",
    seed: int = 2027,
    trials: int = 50,
    scenario: Scenario = Scenario(),
) -> Qualification:
    """Simulate an accelerating turn at 25 Hz with 1 Hz position and 5 Hz velocity."""
    if trials < 1:
        raise ValueError("trials must be positive")
    samples = [
        _trial(child, method, scenario) for child in SeedSequence(seed).spawn(trials)
    ]
    errors = np.stack([s.error for s in samples]).reshape(trials, 5, 3)
    rms = np.sqrt(np.mean(np.sum(errors**2, axis=2), axis=0))
    checkpoints = []
    for step in samples[0].checkpoints:
        points = [sample.checkpoints[step] for sample in samples]
        checkpoints.append(
            Drift(
                time_s=step / _HZ,
                position_rmse_m=sqrt(sum(p.position_squared for p in points) / trials),
                velocity_rmse_m_s=sqrt(
                    sum(p.velocity_squared for p in points) / trials
                ),
                position_rms_sigma_m=sqrt(
                    sum(p.position_variance for p in points) / trials
                ),
            )
        )
    return Qualification(
        scenario=scenario,
        checkpoints=checkpoints,
        method=method,
        seed=seed,
        trials=trials,
        nees=study.summary([s.nees for s in samples], 15),
        position_nis=study.summary([s.position_nis for s in samples], 3),
        velocity_nis=study.summary([s.velocity_nis for s in samples], 3),
        position_rmse_m=float(rms[0]),
        velocity_rmse_m_s=float(rms[1]),
        attitude_rmse_rad=float(rms[2]),
        accel_bias_rmse_m_s2=float(rms[3]),
        gyro_bias_rmse_rad_s=float(rms[4]),
    )


def _main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--method", choices=get_args(eskf.Propagation.__value__), default="sola"
    )
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--seconds", type=int, default=4)
    parser.add_argument("--outage-seconds", type=int, default=0)
    parser.add_argument(
        "--motion", choices=get_args(Motion.__value__), default="constant"
    )
    parser.add_argument(
        "--prior-std",
        type=float,
        help="Independent world acceleration uncertainty in m/s²",
    )
    args = parser.parse_args()
    try:
        scenario = Scenario(
            seconds=args.seconds,
            outage_seconds=args.outage_seconds,
            motion=args.motion,
            prior_std=args.prior_std,
        )
        result = qualify(
            method=args.method, seed=args.seed, trials=args.trials, scenario=scenario
        )
    except ValueError as exc:
        parser.error(str(exc))
    print(dumps(asdict(result), allow_nan=False, indent=2))


if __name__ == "__main__":
    _main()
