"""Compare coasting and rolling motion during a synthetic turn on level ground."""

from argparse import ArgumentParser
from dataclasses import asdict
from json import dumps
from pathlib import Path

import numpy as np

from qualification.experiment import Experiment, Sensors
from qualification.imm_replay import replay
from qualification.imm_scores import summarize
from qualification.road import Car, Drive
from quatops_estimation.eskf import State
from quatops_estimation.navigation_config import NavigationConfig, NavigationSetup

__all__ = ["initial_state", "navigation"]

_DEFAULT = Path(__file__).with_suffix(".json")


def initial_state() -> State:
    """Start facing world x with an estimated forward speed of 8 m/s."""
    return State(
        position=(0.0, 0.0, 0.0),
        velocity=(8.0, 0.0, 0.0),
        attitude=(1.0, 0.0, 0.0, 0.0),
        accel_bias=(0.0, 0.0, 0.0),
        gyro_bias=(0.0, 0.0, 0.0),
        covariance=np.diag(np.repeat([1.0, 0.2, 0.05, 0.1, 0.01], 3) ** 2),
    )


def navigation(prior: State, *, path: Path = _DEFAULT) -> NavigationSetup:
    """Load a motion bank, switching policy and assumed sensor noise from JSON."""
    return NavigationConfig.model_validate_json(path.read_bytes()).initialize(prior)


def _main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument(
        "--navigation",
        type=Path,
        default=_DEFAULT,
        help="Replace both the bank and assumed sensor settings with a navigation JSON file.",
    )
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument(
        "--wheelbase-m",
        type=float,
        default=Car().wheelbase_m,
        help="Simulated vehicle wheelbase only.",
    )
    parser.add_argument(
        "--profile", default="ICM-42688-P", help="Simulated IMU profile only."
    )
    args = parser.parse_args()
    try:
        road = Experiment(
            trajectory=Drive(vehicle=Car(wheelbase_m=args.wheelbase_m)),
            sensors=Sensors(profile=args.profile, hz=20, star_period_s=None),
        )
        setup = navigation(initial_state(), path=args.navigation)
        scores = summarize(replay(road.observations(seed=args.seed), setup=setup))
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(dumps([asdict(s) for s in scores], indent=2, allow_nan=False))


if __name__ == "__main__":
    _main()
