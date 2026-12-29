"""Paired one-step CVAC prediction and nonlinear velocity observation benchmark."""

import tracemalloc
from argparse import ArgumentParser
from dataclasses import asdict, dataclass
from json import dumps
from math import log1p, sqrt
from statistics import median
from time import perf_counter_ns
from typing import get_args

import numpy as np
from numpy.random import default_rng

from qualification import _imu_study as study
from quatops.python import hamilton
from quatops_estimation import eskf, filtering
from quatops_estimation.aerodynamics import Aerodynamics
from quatops_estimation.ensemble import Consistency, summary
from quatops_estimation.filtering import Algorithm, MotionAlgorithm, RootState

__all__ = ["Result", "compare"]

_DT = 0.1
_STD = 0.1
_SPEED = 24.0
_DRAG = 0.01
_TURN = 0.012
_AIR = Aerodynamics.cvac(frame="vtc", coefficient=(-_DRAG, _TURN, 0.0), density=1.0)


@dataclass(frozen=True, slots=True, kw_only=True)
class Result:
    """Posterior velocity error, consistency and median time per prediction and update."""

    algorithm: MotionAlgorithm
    square_root: bool
    velocity_rmse_m_s: float
    velocity_nees: Consistency
    median_us: float
    traced_peak_bytes: int | None = None


def _body_velocity(s: eskf.Nominal) -> hamilton.Vector:
    return hamilton.rotate(hamilton.conjugate(s.attitude), s.velocity)


def _cycle[T: (eskf.State, RootState)](
    state: T, algorithm: MotionAlgorithm, measurement: np.ndarray
) -> T:
    predicted = filtering.predict(
        state,
        model=_AIR,
        gyro=(0.0, 0.0, 0.0),
        dt=_DT,
        gyro_std=0.0,
        gyro_walk_std=0.0,
        accel_walk_std=0.0,
        algorithm=algorithm,
    )
    if algorithm == "hybrid":
        return filtering.observe(
            predicted,
            measurement,
            expected=_body_velocity,
            std=_STD,
            algorithm="ckf",
            active_axes=(3, 4, 5, 6, 7, 8),
        )
    return filtering.observe(
        predicted, measurement, expected=_body_velocity, std=_STD, algorithm=algorithm
    )


def _peak(algorithm: MotionAlgorithm, use_root: bool, seed: int) -> int:
    # Trace a separate warmed-up cycle so timing and Monte Carlo draws stay unchanged.
    if tracemalloc.is_tracing():
        raise RuntimeError(
            "allocation measurement requires an idle tracemalloc session"
        )
    truth = np.array([_SPEED, 0.0, 0.0])
    nav = study.navigation_initial(default_rng(seed), velocity=truth)
    if use_root:
        return _trace_cycle(RootState.from_state(nav), algorithm, truth)
    return _trace_cycle(nav, algorithm, truth)


def _trace_cycle[T: (eskf.State, RootState)](
    prior: T, algorithm: MotionAlgorithm, truth: np.ndarray
) -> int:
    tracemalloc.start()
    try:
        _cycle(prior, algorithm, truth)
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def compare(
    *, trials: int = 100, seed: int = 2027, allocations: bool = False
) -> list[Result]:
    """Run paired independent trials with analytic planar turning truth."""
    if type(trials) is not int or trials < 1:
        raise ValueError("expected positive integer trials")
    ratio = _DRAG * _SPEED * _DT
    heading = _TURN / _DRAG * log1p(ratio)
    velocity = _SPEED / (1 + ratio) * np.array([np.cos(heading), np.sin(heading), 0.0])
    results = []
    methods: tuple[MotionAlgorithm, ...] = (*get_args(Algorithm.__value__), "hybrid")
    for algorithm in methods:
        for use_root in (False, True):
            rng = default_rng(seed)
            scores = []
            times = []
            squared = 0.0
            for _ in range(trials):
                nav = study.navigation_initial(
                    rng, velocity=np.array([_SPEED, 0.0, 0.0])
                )
                measurement = velocity + rng.normal(0, _STD, 3)
                if use_root:
                    prior = RootState.from_state(nav)
                    start = perf_counter_ns()
                    posterior = _cycle(prior, algorithm, measurement)
                    elapsed = perf_counter_ns() - start
                    post = posterior.full()
                else:
                    start = perf_counter_ns()
                    post = _cycle(nav, algorithm, measurement)
                    elapsed = perf_counter_ns() - start
                times.append(elapsed / 1000)
                error = velocity - post.velocity
                squared += float(error @ error)
                scores.append(study.score(error, post.covariance[3:6, 3:6]))
            results.append(
                Result(
                    algorithm=algorithm,
                    square_root=use_root,
                    velocity_rmse_m_s=sqrt(squared / trials),
                    velocity_nees=summary(scores, 3),
                    median_us=median(times),
                    traced_peak_bytes=_peak(algorithm, use_root, seed)
                    if allocations
                    else None,
                )
            )
    return results


def _main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument(
        "--allocations",
        action="store_true",
        help="trace peak Python allocation in a separate cycle",
    )
    args = parser.parse_args()
    try:
        result = compare(
            trials=args.trials, seed=args.seed, allocations=args.allocations
        )
    except ValueError as exc:
        parser.error(str(exc))
    print(dumps([asdict(row) for row in result], allow_nan=False, indent=2))


if __name__ == "__main__":
    _main()
