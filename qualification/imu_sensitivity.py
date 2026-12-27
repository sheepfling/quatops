"""Matched full flights for IMU, sample-rate and external-aiding sensitivity."""

from argparse import ArgumentParser
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from itertools import product
from json import dumps
from pathlib import Path

import numpy as np

from qualification.friendship import CanopyStress, EntryModels
from qualification.friendship_bank import run
from qualification.friendship_imu import Aiding, Mission
from qualification.navigation_scores import evaluate

__all__ = ["Trial", "design"]

_CALIBRATION = "hg1700ag58"


@dataclass(frozen=True, slots=True, kw_only=True)
class Trial:
    """One instrument and aiding schedule with fixed estimator calibration."""

    mission: Mission
    schedule: Aiding
    trace: Path
    calibration: str


def design(
    directory: Path,
    *,
    star_min_altitude_m: float = Mission().star_min_altitude_m,
    seed: int = 81889,
    matched_consumer: bool = False,
) -> Iterator[Trial]:
    """Cross three profiles, two cadences and three entry aiding schedules."""
    profiles = (
        ("ICM-42688-P",) if matched_consumer else ("ideal", _CALIBRATION, "ICM-42688-P")
    )
    for profile, hz, schedule in product(profiles, (10, 20), Aiding):
        yield Trial(
            mission=Mission(
                seed=seed,
                profile=profile,
                hz=hz,
                powered=True,
                star_min_altitude_m=star_min_altitude_m,
                lifting=True,
                inflation_s=5.0,
                canopy_stress=CanopyStress.COMBINED,
            ),
            calibration=profile if matched_consumer else _CALIBRATION,
            schedule=schedule,
            trace=directory / f"{seed}-{profile}-{hz}-{schedule}.npz",
        )


def _fly(trial: Trial) -> None:
    run(
        trial.mission,
        schedule=trial.schedule,
        trace=trial.trace,
        blind=True,
        profile_noise=True,
        noise_profile=trial.calibration,
        entry_models=EntryModels.BOTH,
        early_entry=True,
        estimate_inflation=True,
        adaptive_intervals=True,
        competing_canopy=True,
        adaptive_canopy=True,
        coupled_canopy=True,
        canopy_noise=1e-5,
        canopy_force_floor=0.003,
    )


def _main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=81889)
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument(
        "--matched-consumer",
        action="store_true",
        help="Run only the consumer sensor with its own calibration",
    )
    parser.add_argument(
        "--star-min-altitude-m",
        type=float,
        default=Mission().star_min_altitude_m,
        help="Minimum altitude for simulated star fixes in meters (default 80000)",
    )
    args = parser.parse_args()
    trials = list(
        design(
            args.directory,
            seed=args.seed,
            star_min_altitude_m=args.star_min_altitude_m,
            matched_consumer=args.matched_consumer,
        )
    )
    if not args.score_only:
        if any(t.trace.exists() for t in trials):
            parser.error("choose a fresh directory or use --score-only")
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for _ in pool.map(_fly, trials):
                pass
    rows = []
    for t in trials:
        expected = {
            **asdict(t.mission),
            "vehicle": t.mission.vehicle_json(),
            "schedule": t.schedule,
            "noise_profile": t.calibration,
            "early_entry": True,
            "blind": True,
            "profile_noise": True,
            "entry_models": EntryModels.BOTH,
            "adaptive_intervals": True,
            "adaptive_canopy": True,
            "coupled_canopy": True,
            "canopy_noise": 1e-5,
            "canopy_force_floor": 0.003,
            "algorithm": "ekf",
            "square_root": False,
            "canopy_profile": "",
        }
        with np.load(t.trace, allow_pickle=False) as data:
            for key, value in expected.items():
                if key == "vehicle" and not value and key not in data:
                    continue  # Older archives used the original preset.
                if (
                    0.0
                    if key == "star_min_altitude_m" and key not in data
                    else data[key].item()
                ) != value:
                    raise ValueError(f"{t.trace} has unexpected {key}")
        rows.append(
            {"trace": str(t.trace), **expected, "navigation": asdict(evaluate(t.trace))}
        )
    print(dumps(rows, allow_nan=False, indent=2))


if __name__ == "__main__":
    _main()
