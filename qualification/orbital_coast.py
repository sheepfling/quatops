"""Three synthetic Kepler laps with paired noisy fixes and two tracking gaps."""

from argparse import ArgumentParser
from dataclasses import dataclass
from math import pi, sqrt

import numpy as np
from numpy.random import SeedSequence, default_rng

from qualification.orbital import MU
from quatops_estimation import eskf
from quatops_estimation.forces import CentralGravity, TranslationalDynamics
from quatops_estimation.motion import FreeChain
from quatops_estimation.process_noise import WhiteNoise

__all__ = ["Result", "compare"]

_A = 7_000_000.0
_E = 0.04
_RATE = sqrt(MU / _A**3)
_DT = 2 * pi / (90 * _RATE)
_STD = 1000.0
_STEPS = 270


@dataclass(frozen=True, slots=True, kw_only=True)
class Result:
    """Three-axis prior position RMSE pooled by fix availability, in meters."""

    model: str
    gap_rmse_m: float
    aided_rmse_m: float


def _positions() -> np.ndarray:
    # Kepler's equation gives independent truth at each epoch.
    mean = 2 * pi * np.arange(_STEPS + 1) / 90
    anomaly = mean.copy()
    for _ in range(6):
        anomaly -= (anomaly - _E * np.sin(anomaly) - mean) / (1 - _E * np.cos(anomaly))
    return _A * np.column_stack(
        [np.cos(anomaly) - _E, sqrt(1 - _E**2) * np.sin(anomaly), np.zeros_like(mean)]
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class _Lane:
    name: str
    model: eskf.TranslationModel
    noise: WhiteNoise | None = None
    acceleration_std: float | None = None


def compare(*, trials: int = 4, seed: int = 41) -> list[Result]:
    """Compare persistent velocity, persistent acceleration and two-body gravity."""
    if type(trials) is not int or trials < 1:
        raise ValueError("expected positive trials")
    accel = MU / _A**2
    lanes = [
        _Lane(
            name="velocity",
            model=FreeChain(),
            noise=WhiteNoise(driver="CWCA", spectral_density=accel**2 * _DT),
        ),
        _Lane(
            name="acceleration",
            model=FreeChain(),
            noise=WhiteNoise(
                driver="CWCJ", spectral_density=(accel * _RATE) ** 2 * _DT
            ),
            acceleration_std=accel,
        ),
        _Lane(
            name="gravity",
            model=TranslationalDynamics(forces=[CentralGravity(mu=MU)], substeps=4),
        ),
    ]
    positions = _positions()
    velocity = np.array([0.0, _RATE * _A * sqrt((1 + _E) / (1 - _E)), 0.0])
    gaps = np.zeros(_STEPS + 1, dtype=bool)
    gaps[80:100] = True
    gaps[175:188] = True
    errors = np.zeros((len(lanes), _STEPS))
    for stream in SeedSequence(seed).spawn(trials):
        rng = default_rng(stream)
        initial = eskf.State(
            position=tuple(positions[0] + rng.normal(0.0, _STD, 3)),
            velocity=tuple(velocity + rng.normal(0.0, 10.0, 3)),
            attitude=(1.0, 0.0, 0.0, 0.0),
            accel_bias=(0.0, 0.0, 0.0),
            gyro_bias=(0.0, 0.0, 0.0),
            covariance=np.diag([_STD**2] * 3 + [100.0] * 3 + [0.0] * 9),
        )
        fixes = positions + rng.normal(0.0, _STD, positions.shape)
        for lane, row in zip(lanes, errors, strict=True):
            state = initial
            if lane.acceleration_std is not None:
                state = initial.with_residual_acceleration(std=lane.acceleration_std)
            for k in range(1, _STEPS + 1):
                state = eskf.predict_motion(
                    state,
                    model=lane.model,
                    dt=_DT,
                    gyro=(0, 0, 0),
                    gyro_std=0.0,
                    gyro_walk_std=0.0,
                    accel_walk_std=0.0,
                    process_noise=lane.noise,
                )
                error = positions[k] - state.position
                row[k - 1] += error @ error
                if not gaps[k]:
                    state = eskf.observe_position(state, fixes[k], std=_STD)
    return [
        Result(
            model=lane.name,
            gap_rmse_m=sqrt(float(row[gaps[1:]].mean()) / trials),
            aided_rmse_m=sqrt(float(row[~gaps[1:]].mean()) / trials),
        )
        for lane, row in zip(lanes, errors, strict=True)
    ]


def _main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--trials", type=int, default=4)
    args = parser.parse_args()
    print("Model          Gap RMSE (m)  Aided prior RMSE (m)")
    for result in compare(trials=args.trials, seed=args.seed):
        print(
            f"{result.model:14} {result.gap_rmse_m:12.2f} {result.aided_rmse_m:20.2f}"
        )


if __name__ == "__main__":
    _main()
