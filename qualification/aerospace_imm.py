"""Replay a drag, lateral maneuver and drag sequence through CSAC, CVAC and IMM."""

from argparse import ArgumentParser
from dataclasses import asdict, dataclass, replace
from functools import partial
from json import dumps
from math import log1p, sqrt

import numpy as np
from numpy.random import default_rng

from qualification import _imu_study as study
from quatops_estimation.aerodynamics import Aerodynamics
from quatops_estimation.imm import Bank, Mode

__all__ = ["Segment", "compare"]

_DT = 0.1
_STEPS = 20
_DRAG = 0.01
_LATERAL = 0.012
_SWITCH = np.array([[0.97, 0.03], [0.03, 0.97]])


@dataclass(frozen=True, slots=True, kw_only=True)
class Segment:
    """Pre-correction velocity RMSE over a phase and final mean CVAC probability."""

    phase: str
    csac_rmse_m_s: float
    cvac_rmse_m_s: float
    imm_rmse_m_s: float
    final_cvac_probability: float


def _truth() -> np.ndarray:
    # In planar still air, ds/dt = -D s² and d heading/dt = T s.
    speed = 24.0
    heading = 0.0
    samples = []
    for lateral in (0.0, _LATERAL, 0.0):
        for _ in range(_STEPS):
            heading += lateral / _DRAG * log1p(_DRAG * speed * _DT)
            speed /= 1 + _DRAG * speed * _DT
            samples.append([speed * np.cos(heading), speed * np.sin(heading), 0.0])
    return np.array(samples)


def compare(*, trials: int = 20, seed: int = 2027) -> list[Segment]:
    """Compare independent fixed-mode filters with an interacting pair on shared data."""
    if type(trials) is not int or trials < 1:
        raise ValueError("trials must be a positive integer")
    scalar = Aerodynamics.csac(coefficient=_DRAG, density=1.0)
    vector = Aerodynamics.cvac(frame="vtc", coefficient=(-_DRAG, 0.0, 0.0), density=1.0)
    csac = partial(scalar.initialize, prior=np.array([[0.002**2]]))
    cvac = partial(vector.initialize, prior=np.diag([0.002**2, 0.01**2, 0.01**2]))
    truth = _truth()
    rng = default_rng(seed)
    phases = ("drag", "turn", "return")
    errors = np.zeros((len(phases), 3))
    probabilities = np.zeros(len(phases))
    for _ in range(trials):
        nav = study.navigation_initial(rng, velocity=np.array([24.0, 0.0, 0.0]))
        a = Mode(
            name="CSAC", model=scalar, state=csac(nav), enter=csac, probability=0.5
        )
        b = Mode(
            name="CVAC", model=vector, state=cvac(nav), enter=cvac, probability=0.5
        )
        # Separate singleton banks prevent likelihood underflow in one
        # baseline from suppressing the other baseline's updates.
        banks = [
            Bank(modes=(replace(a, probability=1.0),)),
            Bank(modes=(replace(b, probability=1.0),)),
            Bank(modes=(a, b)),
        ]
        for i, v in enumerate(truth):
            phase = i // _STEPS
            measured = v + rng.normal(0, study.VELOCITY_STD, 3)
            for j, transition in enumerate((np.eye(1), np.eye(1), _SWITCH)):
                prediction = banks[j].predict(
                    transition=transition,
                    gyro=(0, 0, 0),
                    dt=_DT,
                    gyro_std=0.0,
                    gyro_walk_std=0.0,
                    accel_walk_std=0.0,
                )
                diff = v - prediction.estimate().velocity
                errors[phase, j] += diff @ diff
                banks[j] = prediction.observe_velocity(measured, std=study.VELOCITY_STD)
            if (i + 1) % _STEPS == 0:
                probabilities[phase] += banks[2].modes[1].probability
    return [
        Segment(
            phase=name,
            csac_rmse_m_s=sqrt(errors[i, 0] / (trials * _STEPS)),
            cvac_rmse_m_s=sqrt(errors[i, 1] / (trials * _STEPS)),
            imm_rmse_m_s=sqrt(errors[i, 2] / (trials * _STEPS)),
            final_cvac_probability=float(probabilities[i] / trials),
        )
        for i, name in enumerate(phases)
    ]


def _main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2027)
    args = parser.parse_args()
    try:
        result = compare(trials=args.trials, seed=args.seed)
    except ValueError as exc:
        parser.error(str(exc))
    print(dumps([asdict(r) for r in result], allow_nan=False, indent=2))


if __name__ == "__main__":
    _main()
