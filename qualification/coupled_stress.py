"""Reconstruct world acceleration and attitude together with a moving IMU."""

from argparse import ArgumentParser
from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from json import dumps
from math import degrees, sqrt
from statistics import mean

import numpy as np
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


def _trial(case: Case, seed: int, index: int) -> _Errors:
    sensor_seed, scenario_seed = SeedSequence([seed, index]).spawn(2)
    sensor = imu.navigation_imu(sensor_seed)
    rng = default_rng(scenario_seed)
    truth = Rotation.random(random_state=rng)
    # Independent static samples before the first moving IMU interval.
    attitude = imu.References.sample(truth, rng, up=imu.UP, field=imu.FIELD).align()
    state = replace(imu.navigation_initial(rng), attitude=attitude)
    position = np.zeros(3)
    velocity = np.zeros(3)
    sensor.measure(0.0, velocity, truth.as_matrix())
    total = _Errors()
    for k in range(1, _STEPS + 1):
        t = k * _DT
        rate = np.array([1.5 * np.cos(t), 1.2 * np.sin(t), 0.6])
        acceleration = np.array([4 if k <= 120 else -4, 2 * np.sin(t), np.cos(2 * t)])
        position += velocity * _DT + 0.5 * acceleration * _DT**2
        velocity += acceleration * _DT
        next_truth = truth * Rotation.from_rotvec(rate * _DT)
        sample = sensor.measure(t, velocity + t * imu.UP, next_truth.as_matrix())
        force = eskf.SpecificForce(
            accel=tuple(sample.acceleration),
            gravity=tuple(-imu.UP),
            accel_std=imu.ACCEL_DENSITY / sqrt(_DT),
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
            gyro=sample.angular_rate,
            gravity=force.gravity,
            dt=_DT,
            accel_std=force.accel_std,
            gyro_std=imu.GYRO_DENSITY / sqrt(_DT),
            accel_walk_std=imu.ACCEL_WALK,
            gyro_walk_std=imu.BIAS_WALK,
        )
        truth = next_truth
        if k % 10 == 0:
            gps = position + rng.normal(scale=imu.POSITION_STD, size=3)
            if case is Case.CLEAN or not 80 < k <= 160:
                state = eskf.observe_position(state, gps, std=imu.POSITION_STD)
        if k % 4 == 0:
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


def run(case: Case, *, trials: int = 8, seed: int = 2027) -> Result:
    """Replay identical turning, thrust reversal and sensor noise for each case."""
    if trials < 1:
        raise ValueError("trials must be positive")
    rows = [_trial(case, seed, i) for i in range(trials)]
    return Result(
        case=case,
        trials=trials,
        seed=seed,
        attitude_deg=degrees(sqrt(mean(r.angle for r in rows) / _STEPS)),
        acceleration_m_s2=sqrt(mean(r.acceleration for r in rows) / _STEPS),
        acceleration_true_attitude_m_s2=sqrt(mean(r.reference for r in rows) / _STEPS),
        velocity_m_s=sqrt(mean(r.velocity for r in rows) / _STEPS),
        position_m=sqrt(mean(r.position for r in rows) / _STEPS),
        false_used=sum(r.false_used for r in rows),
        clean_after_used=sum(r.clean_after_used for r in rows),
    )


def _main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()
    for case in Case:
        print(
            dumps(
                asdict(run(case, trials=args.trials, seed=args.seed)), allow_nan=False
            ),
            flush=True,
        )


if __name__ == "__main__":
    _main()
