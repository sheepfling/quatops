"""Vector acquisition, disturbed references and recovery after inertial drift."""

from argparse import ArgumentParser
from dataclasses import asdict, dataclass
from enum import StrEnum
from json import dumps
from math import degrees, radians, sqrt
from statistics import mean, median

import numpy as np
from numpy.random import Generator, default_rng
from scipy.spatial.transform import Rotation

from qualification import _imu_study as imu
from quatops.python import hamilton
from quatops_estimation import mekf

__all__ = ["Case", "Result", "run"]

_DT = 0.1
_GYRO_STD = imu.GYRO_DENSITY / sqrt(_DT)
_TRACKER_STD = 0.005
_GATE = 16.27


class Case(StrEnum):
    """Disturbance applied after two seconds of clean vector tracking."""

    CLEAN = "clean"
    ACCEL = "accel"
    MAGNETIC = "magnetic"
    BOTH = "both"
    FALSE_TRACKER = "false_tracker"
    DRIFT = "drift"


@dataclass(frozen=True, slots=True, kw_only=True)
class Result:
    """Angular RMS across trials and counts of recovery outcomes."""

    case: Case
    protected: bool
    trials: int
    seed: int
    duration_s: int
    initial_deg: float
    worst_deg: float
    disturbance_end_deg: float
    terminal_deg: float
    terminal_bias_rad_s: float
    recovered: int
    median_recovery_s: float | None
    false_fixes_used: int
    true_fixes_used: int
    resets: int


@dataclass(frozen=True, slots=True, kw_only=True)
class _Trial:
    initial: float
    peak: float
    disturbed: float
    terminal: float
    bias_sq: float
    recovery: float | None
    false_used: int
    true_used: int
    reset: bool


def _sample(truth: Rotation, rng: Generator, case: Case) -> imu.References:
    up = imu.UP
    field = imu.FIELD
    if case in (Case.ACCEL, Case.BOTH):
        up = up + [4.0, -2.0, 0.0]
    if case in (Case.MAGNETIC, Case.BOTH):
        # A norm check alone cannot detect a rotated field.
        field = Rotation.from_euler("z", 60, degrees=True).apply(field)
    return imu.References.sample(truth, rng, up=up, field=field)


def _error(state: mekf.State, truth: Rotation) -> float:
    estimate = Rotation.from_quat(hamilton.to_xyzw(state.attitude))
    return float((estimate.inv() * truth).magnitude())


def _trial(case: Case, protected: bool, duration: int, seed: int, index: int) -> _Trial:
    rng = default_rng([seed, index])
    truth = Rotation.random(random_state=rng)
    bias = rng.normal(scale=imu.BIAS_STD, size=3)
    state = imu.initial(_sample(truth, rng, Case.CLEAN).align())
    initial = _error(state, truth)
    end = 20 + 10 * duration
    peak = initial
    disturbed = 0.0
    streak = false_used = true_used = 0
    recovery = None
    reset = False
    candidate: hamilton.Quaternion | None = None
    for k in range(1, end + 51):
        active = 20 < k <= end
        t = (k - 1) * _DT
        rate = np.array([0.4 * np.cos(t), 0.3 * np.sin(2 * t), 0.2])
        truth = truth * Rotation.from_rotvec(rate * _DT)
        gyro = rate + bias + rng.normal(scale=_GYRO_STD, size=3)
        bias += rng.normal(scale=imu.BIAS_WALK * sqrt(_DT), size=3)
        if candidate is not None:
            candidate = hamilton.boxplus(
                candidate, (gyro - state.bias) * _DT, frame="body"
            )
        state = mekf.predict(
            state, gyro, dt=_DT, gyro_std=_GYRO_STD, bias_walk_std=imu.BIAS_WALK
        )
        refs = _sample(truth, rng, case if active else Case.CLEAN)
        noise = Rotation.from_rotvec(rng.normal(scale=_TRACKER_STD, size=3))
        if not (active and case is Case.DRIFT):
            # At resumption wait for two mutually consistent vector solutions.
            # Neither observation is fused again on the reset epoch.
            if case is Case.DRIFT and protected and k > end and not reset:
                fit = refs.align()
                if (
                    candidate is not None
                    and hamilton.rotation_distance(candidate, fit) < 0.08
                ):
                    cov = np.zeros((6, 6))
                    cov[:3, :3] = np.eye(3) * imu.ANGLE_STD**2
                    cov[3:, 3:] = state.covariance[3:, 3:]
                    state = mekf.State(attitude=fit, bias=state.bias, covariance=cov)
                    reset = True
                    candidate = None
                else:
                    candidate = fit
            elif case is Case.FALSE_TRACKER and k > 20:
                # A constant world-frame error preserves all body increments.
                reading = truth * noise
                if active:
                    reading = Rotation.from_euler("z", 60, degrees=True) * reading
                measured = hamilton.from_xyzw(reading.as_quat())
                if (
                    not protected
                    or hamilton.rotation_distance(refs.align(), measured) < 0.08
                ):
                    state = mekf.observe_attitude(state, measured, std=_TRACKER_STD)
                    false_used += int(active)
                    true_used += int(not active)
            else:
                gate = _GATE if protected else None
                state = mekf.observe_vector(
                    state,
                    world=imu.UP,
                    body=refs.force,
                    std=imu.STATIC_ACCEL_STD,
                    max_nis=gate,
                )
                state = mekf.observe_vector(
                    state,
                    world=imu.FIELD,
                    body=refs.field,
                    std=imu.FIELD_STD,
                    max_nis=gate,
                )
        error = _error(state, truth)
        peak = max(peak, error)
        if k == end:
            disturbed = error
        if k > end:
            streak = streak + 1 if error < radians(1) else 0
            if streak == 11 and recovery is None:
                recovery = (k - end) * _DT
    delta = bias - state.bias
    np.linalg.cholesky(state.covariance)
    return _Trial(
        initial=initial,
        peak=peak,
        disturbed=disturbed,
        terminal=_error(state, truth),
        bias_sq=float(delta @ delta),
        recovery=recovery,
        false_used=false_used,
        true_used=true_used,
        reset=reset,
    )


def run(
    case: Case,
    *,
    protected: bool,
    trials: int = 8,
    seed: int = 2027,
    drift_s: int = 300,
) -> Result:
    """Compare matched histories with and without the scenario's recovery policy."""
    if trials < 1 or drift_s < 1:
        raise ValueError("trials and drift_s must be positive")
    duration = drift_s if case is Case.DRIFT else 5
    rows = [_trial(case, protected, duration, seed, i) for i in range(trials)]
    times = [r.recovery for r in rows if r.recovery is not None]
    return Result(
        case=case,
        protected=protected,
        trials=trials,
        seed=seed,
        duration_s=duration,
        initial_deg=degrees(sqrt(mean(r.initial**2 for r in rows))),
        worst_deg=degrees(max(r.peak for r in rows)),
        disturbance_end_deg=degrees(sqrt(mean(r.disturbed**2 for r in rows))),
        terminal_deg=degrees(sqrt(mean(r.terminal**2 for r in rows))),
        terminal_bias_rad_s=sqrt(mean(r.bias_sq for r in rows)),
        recovered=len(times),
        median_recovery_s=median(times) if times else None,
        false_fixes_used=sum(r.false_used for r in rows),
        true_fixes_used=sum(r.true_used for r in rows),
        resets=sum(r.reset for r in rows),
    )


def _main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--drift-s", type=int, default=300)
    parser.add_argument("--case", type=Case, choices=list(Case), action="append")
    args = parser.parse_args()
    for case in args.case or list(Case):
        for protected in (False, True):
            row = run(
                case,
                protected=protected,
                trials=args.trials,
                seed=args.seed,
                drift_s=args.drift_s,
            )
            print(dumps(asdict(row), allow_nan=False), flush=True)


if __name__ == "__main__":
    _main()
