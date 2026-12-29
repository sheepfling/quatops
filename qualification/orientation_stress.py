"""Paired cold starts and tracker reacquisition for the six-state MEKF."""

from argparse import ArgumentParser
from collections.abc import Callable
from dataclasses import asdict, dataclass
from enum import StrEnum
from json import dumps
from math import degrees, radians, sqrt
from statistics import mean, median
from typing import get_args

import numpy as np
from numpy.random import default_rng
from scipy.spatial.transform import Rotation

from quatops.python import hamilton
from quatops_estimation import mekf

__all__ = ["Case", "Result", "run"]

_DT = 0.05
_TRACKER = 0.005
_GYRO = 0.01
_BIAS = 0.02
_GATE = 16.27
_STEPS = 80
_WINDOW = 20


class Case(StrEnum):
    """A gated baseline and two disturbances during tracker loss."""

    START = "start"
    OUTAGE = "outage"
    CLIPPED = "clipped"

    @property
    def resume(self) -> int:
        """First available tracker epoch after startup or loss."""
        return 2 if self is Case.START else 42


@dataclass(frozen=True, slots=True, kw_only=True)
class Result:
    """Independent terminal statistics and sustained acquisition per condition."""

    case: Case
    degrees_initial: float
    algorithm: mekf.Algorithm
    square_root: bool
    realign: bool
    seed: int
    trials: int
    settled: int
    median_settle_s: float | None
    locked_out: int
    resets: int
    attitude_rmse_deg: float
    bias_rmse_rad_s: float
    nees: float
    nis: float


@dataclass(frozen=True, slots=True, kw_only=True)
class _Trial:
    settled_s: float | None
    locked_out: bool
    reset: bool
    angle_sq: float
    bias_sq: float
    nees: float
    nis: float


def _full(state: mekf.State | mekf.RootState) -> mekf.State:
    return state.full() if isinstance(state, mekf.RootState) else state


def _trial[T: (mekf.State, mekf.RootState)](
    initial: float,
    case: Case,
    algorithm: mekf.Algorithm,
    represent: Callable[[mekf.State], T],
    realign: bool,
    seed: int,
    index: int,
) -> _Trial:
    rng = default_rng([seed, index])
    truth = Rotation.random(random_state=rng)
    axis = rng.normal(size=3)
    prior = truth * Rotation.from_rotvec(radians(initial) * axis / np.linalg.norm(axis))
    bias = rng.normal(scale=_BIAS, size=3)
    gyro_noise = rng.normal(scale=_GYRO, size=(_STEPS, 3))
    tracker_noise = rng.normal(scale=_TRACKER, size=(_STEPS, 3))
    base = mekf.State(
        attitude=hamilton.from_xyzw(prior.as_quat()),
        bias=(0.0, 0.0, 0.0),
        covariance=np.diag([0.02**2] * 3 + [_BIAS**2] * 3),
    )
    state = represent(base)
    accepted = rejects = streak = 0
    candidate: hamilton.Quaternion | None = None
    reset = False
    settled = None
    nis = 0.0
    for k in range(1, _STEPS + 1):
        # A coning rate with two reversals, held constant over each gyro sample.
        t = (k - 1) * _DT
        rate = np.array([4 * np.cos(5 * t), 4 * np.sin(5 * t), 2 if 1 <= t < 3 else -2])
        truth = truth * Rotation.from_rotvec(rate * _DT)
        gyro = rate + bias + gyro_noise[k - 1]
        missing = case is not Case.START and 10 < k < case.resume
        if missing and case is Case.CLIPPED:
            gyro = np.clip(gyro, -1.5, 1.5)
        if missing:
            candidate = None
            rejects = 0
        elif candidate is not None:
            candidate = hamilton.boxplus(
                candidate, (gyro - state.bias) * _DT, frame="body"
            )
        state = mekf.predict(
            state, gyro, dt=_DT, gyro_std=_GYRO, bias_walk_std=0.0, algorithm=algorithm
        )
        if k % 2 == 0 and not missing:
            reading = truth * Rotation.from_rotvec(tracker_noise[k - 1])
            if k == 8:  # An isolated bad fix must not trigger a reset by itself.
                reading = reading * Rotation.from_rotvec([0.8, 0.0, 0.0])
            measured = hamilton.from_xyzw(reading.as_quat())
            if k == _STEPS:
                innovation = np.asarray(
                    hamilton.boxminus(measured, state.attitude, frame="body")
                )
                s = _full(state).covariance[:3, :3] + _TRACKER**2 * np.eye(3)
                nis = float(innovation @ np.linalg.solve(s, innovation))
            if (
                candidate is not None
                and hamilton.rotation_distance(candidate, measured) > 0.04
            ):
                rejects = 0
            candidate = None
            if realign and rejects >= 3 and not reset:
                # Preserve the bias marginal, discard stale cross-correlation.
                cov = np.zeros((6, 6))
                cov[:3, :3] = np.eye(3) * _TRACKER**2
                cov[3:, 3:] = _full(state).covariance[3:, 3:]
                aligned = mekf.State(attitude=measured, bias=state.bias, covariance=cov)
                state = represent(aligned)
                reset = True
                rejects = 0
            else:
                posterior = mekf.observe_attitude(
                    state, measured, std=_TRACKER, max_nis=_GATE, algorithm=algorithm
                )
                if posterior is state:
                    if realign and not reset:
                        candidate = measured
                        rejects += 1
                else:
                    rejects = 0
                    accepted += int(k >= case.resume)
                state = posterior
        if k >= case.resume:
            error = (
                Rotation.from_quat(hamilton.to_xyzw(state.attitude)).inv() * truth
            ).as_rotvec()
            streak = streak + 1 if np.linalg.norm(error) < radians(1) else 0
            if streak == _WINDOW + 1 and settled is None:
                settled = (k - case.resume) * _DT
    delta = bias - state.bias
    joint = np.concatenate([error, delta])
    whitened = np.linalg.solve(np.linalg.cholesky(_full(state).covariance), joint)
    return _Trial(
        settled_s=settled,
        locked_out=accepted == 0,
        reset=reset,
        angle_sq=float(error @ error),
        bias_sq=float(delta @ delta),
        nees=float(whitened @ whitened),
        nis=nis,
    )


def run(
    *,
    degrees_initial: float,
    case: Case = Case.START,
    algorithm: mekf.Algorithm = "ekf",
    square_root: bool = False,
    realign: bool = False,
    trials: int = 8,
    seed: int = 2027,
) -> Result:
    """Replay paired random axes and sensor histories for one condition."""
    if not 0 <= degrees_initial <= 180 or trials < 1:
        raise ValueError("expected 0 to 180 degrees and at least one trial")
    rows = [
        _trial(
            degrees_initial,
            case,
            algorithm,
            mekf.RootState.from_state,
            realign,
            seed,
            i,
        )
        if square_root
        else _trial(
            degrees_initial, case, algorithm, lambda state: state, realign, seed, i
        )
        for i in range(trials)
    ]
    times = [r.settled_s for r in rows if r.settled_s is not None]
    return Result(
        case=case,
        degrees_initial=degrees_initial,
        algorithm=algorithm,
        square_root=square_root,
        realign=realign,
        seed=seed,
        trials=trials,
        settled=len(times),
        median_settle_s=median(times) if times else None,
        locked_out=sum(r.locked_out for r in rows),
        resets=sum(r.reset for r in rows),
        attitude_rmse_deg=degrees(sqrt(mean(r.angle_sq for r in rows))),
        bias_rmse_rad_s=sqrt(mean(r.bias_sq for r in rows)),
        nees=mean(r.nees for r in rows),
        nis=mean(r.nis for r in rows),
    )


def _main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--trials", type=int, default=8)
    parser.add_argument("--angle", type=float, action="append")
    parser.add_argument("--case", type=Case, choices=list(Case), action="append")
    algorithms = get_args(mekf.Algorithm.__value__)
    parser.add_argument("--algorithm", choices=algorithms, action="append")
    args = parser.parse_args()
    for case in args.case or list(Case):
        angles = [0, 5, 15, 45, 90, 135, 179.9, 180] if case is Case.START else [0]
        for angle in args.angle or angles:
            for algorithm in args.algorithm or algorithms:
                for root in (False, True):
                    for reset in (False, True):
                        row = run(
                            degrees_initial=angle,
                            case=case,
                            algorithm=algorithm,
                            square_root=root,
                            realign=reset,
                            trials=args.trials,
                            seed=args.seed,
                        )
                        print(dumps(asdict(row), allow_nan=False), flush=True)


if __name__ == "__main__":
    _main()
