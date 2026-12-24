"""Reconstruct world acceleration and attitude together with a moving IMU."""

from argparse import ArgumentParser
from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from importlib.metadata import version
from json import dumps
from math import degrees, isclose, sqrt
from statistics import mean

import numpy as np
from imu_error_model import (
    ImuModel,
    LoadedProfile,
    list_example_profiles,
    load_example_profile,
)
from numpy.random import SeedSequence, default_rng
from scipy.spatial.transform import Rotation

from qualification import _imu_study as imu
from quatops.python import hamilton
from quatops_estimation import eskf

__all__ = ["Case", "Result", "run"]

_DT = 0.05
_STEPS = 240
_STAR_STD = 0.005


class Case(StrEnum):
    """Identical IMU histories with different external aiding."""

    CLEAN = "clean"
    GPS_GAP = "gps_gap"
    UNCHECKED = "unchecked"
    GATED = "gated"


@dataclass(frozen=True, slots=True, kw_only=True)
class Result:
    """Whole-trajectory RMS vector errors and tracker acceptance counts."""

    case: Case
    trials: int
    seed: int
    attitude_deg: float
    acceleration_m_s2: float
    acceleration_true_attitude_m_s2: float
    velocity_m_s: float
    position_m: float
    profile: str | None = None
    nominal_period_s: float | None = None
    imu_hz: int = round(1 / _DT)
    simulator_version: str = version("imu-error-model")
    false_used: int
    clean_after_used: int


@dataclass(slots=True, kw_only=True)
class _Errors:
    angle: float = 0.0
    acceleration: float = 0.0
    reference: float = 0.0
    velocity: float = 0.0
    position: float = 0.0
    false_used: int = 0
    clean_after_used: int = 0


def _substeps(profile: LoadedProfile | None, native_rate: bool) -> int:
    if not native_rate:
        return 1
    if profile is None or profile.sample_period_s is None:
        raise ValueError("native rate requires a profile with a sample period")
    ratio = _DT / profile.sample_period_s
    count = round(ratio)
    if count < 1 or not isclose(ratio, count, rel_tol=1e-6):
        raise ValueError("profile rate must be a multiple of the 20 Hz motion grid")
    return count


def _trial(
    case: Case, seed: int, index: int, profile: LoadedProfile | None, substeps: int
) -> _Errors:
    sensor_seed, scenario_seed = SeedSequence([seed, index]).spawn(2)
    sensor = (
        imu.navigation_imu(sensor_seed)
        if profile is None
        else ImuModel(profile.config, rng=default_rng(sensor_seed))
    )
    # Profiles may encode increments as counts, independently per channel.
    cfg = sensor.config
    accel_scale = cfg.accelerometer.output_scale * cfg.output_scale_accelerometer
    gyro_scale = cfg.gyroscope.output_scale * cfg.output_scale_gyroscope
    if not accel_scale or not gyro_scale:
        raise ValueError("profile output scales must be nonzero")
    dt = _DT / substeps
    rng = default_rng(scenario_seed)
    truth = Rotation.random(random_state=rng)
    # Independent static samples before the first moving IMU interval.
    attitude = imu.References.sample(truth, rng, up=imu.UP, field=imu.FIELD).align()
    state = replace(imu.navigation_initial(rng), attitude=attitude)
    position = np.zeros(3)
    velocity = np.zeros(3)
    sensor.measure(0.0, velocity, truth.as_matrix())
    total = _Errors()
    for tick in range(1, _STEPS * substeps + 1):
        k = (tick - 1) // substeps + 1
        boundary = tick % substeps == 0
        t = k * _DT
        rate = np.array([1.5 * np.cos(t), 1.2 * np.sin(t), 0.6])
        acceleration = np.array([4 if k <= 120 else -4, 2 * np.sin(t), np.cos(2 * t)])
        position += velocity * dt + 0.5 * acceleration * dt**2
        velocity += acceleration * dt
        next_truth = truth * Rotation.from_rotvec(rate * dt)
        sample = sensor.measure(
            tick * dt, velocity + tick * dt * imu.UP, next_truth.as_matrix()
        )
        force = eskf.SpecificForce(
            accel=tuple(sample.acceleration / accel_scale),
            gravity=tuple(-imu.UP),
            accel_std=imu.ACCEL_DENSITY / sqrt(dt),
        )
        # The instrument reports interval increments in the starting axes.
        # Use the same estimated bias in both paths to isolate rotation error.
        error = np.asarray(force.acceleration(state)) - acceleration
        reference = (
            truth.apply(np.asarray(force.accel) - state.accel_bias)
            - imu.UP
            - acceleration
        )
        total.acceleration += float(error @ error)
        total.reference += float(reference @ reference)
        state = eskf.predict(
            state,
            accel=force.accel,
            gyro=sample.angular_rate / gyro_scale,
            gravity=force.gravity,
            dt=dt,
            accel_std=force.accel_std,
            gyro_std=imu.GYRO_DENSITY / sqrt(dt),
            accel_walk_std=imu.ACCEL_WALK,
            gyro_walk_std=imu.BIAS_WALK,
        )
        truth = next_truth
        if boundary and k % 10 == 0:
            gps = position + rng.normal(scale=imu.POSITION_STD, size=3)
            if case is Case.CLEAN or not 80 < k <= 160:
                state = eskf.observe_position(state, gps, std=imu.POSITION_STD)
        if boundary and k % 4 == 0:
            stars = truth * Rotation.from_rotvec(rng.normal(scale=_STAR_STD, size=3))
            fault = case in (Case.UNCHECKED, Case.GATED) and 80 < k <= 160
            if fault:
                stars = Rotation.from_euler("z", 60, degrees=True) * stars
            update = eskf.observe_attitude(
                state,
                hamilton.from_xyzw(stars.as_quat()),
                std=_STAR_STD,
                max_nis=16.27 if case is Case.GATED else None,
            )
            if update is not state:
                total.false_used += int(fault)
                total.clean_after_used += int(k > 160)
            state = update
        estimate = Rotation.from_quat(hamilton.to_xyzw(state.attitude))
        total.angle += float((estimate.inv() * truth).magnitude() ** 2)
        total.velocity += float(np.sum((velocity - state.velocity) ** 2))
        total.position += float(np.sum((position - state.position) ** 2))
    np.linalg.cholesky(state.covariance)
    return total


def run(
    case: Case,
    *,
    trials: int = 8,
    seed: int = 2027,
    profile: str | None = None,
    native_rate: bool = False,
) -> Result:
    """Replay paired turns and thrust reversal with fixed estimator tuning.

    Supply a packaged imu-error-model profile name to change the simulated
    instrument. Use native_rate for its nominal IMU cadence. The default
    keeps all profiles on the 20 Hz grid for a common bandwidth.
    """
    if trials < 1:
        raise ValueError("trials must be positive")
    loaded = load_example_profile(profile) if profile is not None else None
    substeps = _substeps(loaded, native_rate)
    samples = _STEPS * substeps
    rows = [_trial(case, seed, i, loaded, substeps) for i in range(trials)]
    return Result(
        case=case,
        profile=str(loaded.source_path) if loaded else None,
        nominal_period_s=loaded.sample_period_s if loaded else None,
        imu_hz=round(substeps / _DT),
        trials=trials,
        seed=seed,
        attitude_deg=degrees(sqrt(mean(r.angle for r in rows) / samples)),
        acceleration_m_s2=sqrt(mean(r.acceleration for r in rows) / samples),
        acceleration_true_attitude_m_s2=sqrt(mean(r.reference for r in rows) / samples),
        velocity_m_s=sqrt(mean(r.velocity for r in rows) / samples),
        position_m=sqrt(mean(r.position for r in rows) / samples),
        false_used=sum(r.false_used for r in rows),
        clean_after_used=sum(r.clean_after_used for r in rows),
    )


def _main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2027)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--profile", action="append", help="packaged name, repeatable"
    )
    selection.add_argument("--all-profiles", action="store_true")
    selection.add_argument("--list-profiles", action="store_true")
    parser.add_argument(
        "--native-rate",
        action="store_true",
        help="use the nominal profile sampling period",
    )
    parser.add_argument("--case", type=Case, choices=list(Case), action="append")
    args = parser.parse_args()
    if args.list_profiles:
        print(*list_example_profiles(None), sep="\n")
        return
    if args.native_rate and not (args.profile or args.all_profiles):
        parser.error("--native-rate requires --profile or --all-profiles")
    profiles = (
        list_example_profiles(None) if args.all_profiles else args.profile or [None]
    )
    for profile in profiles:
        for case in args.case or Case:
            row = run(
                case,
                trials=args.trials,
                seed=args.seed,
                profile=profile,
                native_rate=args.native_rate,
            )
            print(dumps(asdict(row), allow_nan=False), flush=True)


if __name__ == "__main__":
    _main()
