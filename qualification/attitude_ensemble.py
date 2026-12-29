"""Paired attitude replays with independent SciPy truth and tracker readings."""

from argparse import ArgumentParser
from dataclasses import dataclass

import numpy as np
from numpy.random import Generator
from scipy.spatial.transform import Rotation

from quatops.python import hamilton
from quatops_estimation.ensemble import Result, Trial, compare
from quatops_estimation.inference import (
    AttitudeSpace,
    Estimate,
    Observation,
    Partition,
    ProcessModel,
)
from quatops_estimation.verification import Epoch

__all__ = ["run"]

_RATE = np.array([0.3, -0.4, 0.1])
_STD = 0.01


class _BodyRate(ProcessModel[hamilton.Quaternion, np.ndarray]):
    def partition(self, point: hamilton.Quaternion) -> Partition:
        return Partition(nonlinear=(0, 1, 2))

    def propagate(
        self, point: hamilton.Quaternion, control: np.ndarray, dt: float
    ) -> hamilton.Quaternion:
        return hamilton.boxplus(point, dt * control, frame="body")


@dataclass(frozen=True, slots=True, kw_only=True)
class _Tracker(Observation[hamilton.Quaternion]):
    attitude: hamilton.Quaternion
    std: float

    def residual(self, point: hamilton.Quaternion) -> np.ndarray:
        return np.asarray(hamilton.boxminus(self.attitude, point, frame="body"))

    def jacobian(self, point: hamilton.Quaternion) -> np.ndarray:
        return np.eye(3)

    def noise(self, point: hamilton.Quaternion) -> np.ndarray:
        return np.eye(3) * self.std**2


def _trial(rng: Generator, std: float) -> Trial[hamilton.Quaternion, np.ndarray]:
    prior = Estimate(
        space=AttitudeSpace(),
        point=hamilton.from_xyzw(
            Rotation.from_rotvec(0.02 * rng.normal(size=3)).as_quat()
        ),
        factor=0.02 * np.eye(3),
    )
    history: list[Epoch[hamilton.Quaternion, np.ndarray]] = []
    for k in range(1, 25):
        truth = Rotation.from_rotvec(_RATE * (k * 0.1))
        reading = truth * Rotation.from_rotvec(_STD * rng.normal(size=3))
        history.append(
            Epoch(
                dt=0.1,
                control=_RATE,
                truth=hamilton.from_xyzw(truth.as_quat()),
                measurements=(
                    _Tracker(attitude=hamilton.from_xyzw(reading.as_quat()), std=std),
                ),
            )
        )
    return Trial(prior=prior, epochs=history)


def run(
    *, trials: int = 64, seed: int = 41, first_trial: int = 0, optimistic: bool = False
) -> list[Result]:
    """Compare predictions with a common EKF tracker update and fixed truth noise."""
    std = _STD / 3 if optimistic else _STD
    return compare(
        lambda rng: _trial(rng, std),
        model=_BodyRate(),
        trials=trials,
        first_trial=first_trial,
        seed=seed,
        limits=[0.1] * 3,
        update_algorithm="ekf",
    )


def _main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=64)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--first-trial", type=int, default=0)
    args = parser.parse_args()
    print(
        f"seed={args.seed} first_trial={args.first_trial} trials={args.trials} update=ekf"
    )
    print(
        "tracker     predict    NEES    NIS   diverged   95% rate interval   median ms"
    )
    for optimistic in (False, True):
        results = run(
            trials=args.trials,
            seed=args.seed,
            first_trial=args.first_trial,
            optimistic=optimistic,
        )
        label = "optimistic" if optimistic else "calibrated"
        for row in results:
            nees = f"{row.nees.mean:.2f}" if row.nees else "n/a"
            print(
                f"{label:11} {row.algorithm:7} {nees:>7} {row.nis[0].mean:6.2f} {row.divergence_rate:9.1%}   [{row.divergence_lower:6.1%}, {row.divergence_upper:6.1%}] {row.median_filter_seconds * 1000:10.3f}"
            )
            if row.diverged_trials:
                print("  Diverged trials", row.diverged_trials)
    interval = results[0].nis[0]
    print(
        f"Nominal 95% range for each terminal mean [{interval.lower:.3f}, {interval.upper:.3f}]"
    )


if __name__ == "__main__":
    _main()
