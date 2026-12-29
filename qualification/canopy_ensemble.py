"""Matched randomized flights for canopy consistency and model discrimination."""

from argparse import ArgumentParser
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from json import dumps
from math import tau
from pathlib import Path
from random import Random
from statistics import fmean

import numpy as np
from scipy.stats import chi2

from qualification.canopy_truth import CanopyProfile
from qualification.friendship import CanopyStress, EntryModels, Phase
from qualification.friendship_bank import run
from qualification.friendship_imu import Mission
from qualification.navigation_scores import evaluate

__all__ = ["FlightScore", "design", "score"]

_EXPECTED = {
    CanopyStress.NONE: "chute/scalar",
    CanopyStress.ASYMMETRIC: "chute/scalar",
    CanopyStress.WIND: "chute/wind",
    CanopyStress.SWING: "chute/oscillating",
    CanopyStress.COMBINED: "chute/oscillating",
}
_HANDOFF_S = 15.0
_LIMIT = float(chi2.ppf(0.95, 6))


def design(
    *,
    star_min_altitude_m: float = Mission().star_min_altitude_m,
    seed: int,
    blocks: int,
    randomize_canopy: bool = False,
    stratified: bool = False,
) -> Iterator[Mission]:
    """Pair disturbances on each IMU seed and opening duration.

    Stratified blocks span one full circle and a shuffled frequency grid.
    The high gust and swing coincide in frequency within a block.
    """
    if randomize_canopy and stratified:
        raise ValueError("choose random or stratified canopy sampling")
    if stratified and blocks < 2:
        raise ValueError("stratification needs at least two blocks")
    if not 1 <= blocks <= 90000:
        raise ValueError("expected 1 to 90000 independent seeds")
    rng = Random(seed)
    weather = Random(f"canopy:{seed}")
    if stratified:
        frequencies = np.linspace(0.08, 0.325, blocks).tolist()
        weather.shuffle(frequencies)
    used: set[int] = set()
    while len(used) < blocks:
        sensor = rng.randrange(10000, 100000)
        if sensor in used:
            continue
        used.add(sensor)
        duration = round(rng.uniform(2, 9), 2)
        profile = None
        if randomize_canopy or stratified:
            profile = CanopyProfile.draw(weather.getrandbits(32))
            if stratified:
                frequency = frequencies.pop()
                low, mid, fast = profile.gusts
                profile = replace(
                    profile,
                    direction_rad=tau * (len(used) - 1 + weather.random()) / blocks,
                    swing_hz=frequency,
                    gusts=(low, mid, replace(fast, frequency_hz=frequency)),
                )
        for stress in CanopyStress:
            yield Mission(
                powered=True,
                star_min_altitude_m=star_min_altitude_m,
                lifting=True,
                seed=sensor,
                inflation_s=duration,
                canopy_stress=stress,
                canopy_profile=profile,
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class FlightScore:
    """Canopy PV diagnostics and settled mode evidence for one continuous flight."""

    seed: int
    inflation_s: float
    stress: CanopyStress
    velocity_rms: float
    nees: float
    handoff_nees: float
    settled_nees: float
    peak_nees: float
    coverage: float
    nis: float
    winner: str
    expected_mass: float


def score(path: Path) -> FlightScore:
    """Weight by elapsed time, splitting intervals across the handoff boundary.

    Coverage is time inside the nominal 95% joint PV ellipsoid. NIS counts
    each available fix once. Winner uses mean posterior after the first 15 s.
    """
    with np.load(path, allow_pickle=False) as trace:
        rows = np.flatnonzero(trace["phase"] == Phase.CHUTE)
        if not rows.size or rows[0] == 0 or np.any(np.diff(rows) != 1):
            raise ValueError("expected one canopy segment preceded by entry")
        seconds = trace["seconds"]
        dt = seconds[rows] - seconds[rows - 1]
        early = np.minimum(
            dt, np.maximum(0, _HANDOFF_S - (seconds[rows - 1] - seconds[rows[0] - 1]))
        )
        late = dt - early
        if not np.isfinite(dt).all() or np.any(dt <= 0) or not late.sum():
            raise ValueError("expected increasing timestamps and settled descent")
        modes = trace["modes"].tolist()
        stress = CanopyStress(str(trace["canopy_stress"]))
        if not set(_EXPECTED.values()).issubset(modes):
            raise ValueError("expected competing canopy modes")
        posterior = trace["posterior"][rows]
        if not np.allclose(posterior.sum(axis=1), 1) or np.any(posterior < 0):
            raise ValueError("invalid posterior probabilities")
        mass = np.average(posterior, axis=0, weights=late)
        nees = trace["pv_nees"][rows]
        speed2 = np.sum(trace["error"][rows, 3:6] ** 2, axis=1)
        if (
            not np.isfinite(nees).all()
            or np.any(nees < 0)
            or not np.isfinite(speed2).all()
        ):
            raise ValueError("invalid position or velocity score")
        white = trace["pv_white"][rows]
        fixes = white[~np.isnan(white).all(axis=1)]
        if not len(fixes) or not np.isfinite(fixes).all():
            raise ValueError("expected finite position and velocity fixes")
        return FlightScore(
            seed=int(trace["seed"]),
            inflation_s=float(trace["inflation_s"]),
            stress=stress,
            velocity_rms=float(np.sqrt(np.average(speed2, weights=dt))),
            nees=float(np.average(nees, weights=dt)),
            handoff_nees=float(np.average(nees, weights=early)),
            settled_nees=float(np.average(nees, weights=late)),
            peak_nees=float(nees.max()),
            coverage=float(np.average(nees <= _LIMIT, weights=dt)),
            nis=float(np.mean(np.sum(fixes**2, axis=1))),
            winner=modes[int(mass.argmax())],
            expected_mass=float(mass[modes.index(_EXPECTED[stress])]),
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class _Trial:
    mission: Mission
    directory: Path
    adaptive: bool
    early_entry: bool
    coupled: bool
    noise: float
    floor: float

    @property
    def path(self) -> Path:
        return self.directory / f"{self.mission.seed}-{self.mission.canopy_stress}.npz"


def _existing(trial: _Trial) -> FlightScore:
    """Reject stale or mismatched traces before aggregating previous runs."""
    with np.load(trial.path, allow_pickle=False) as trace:
        expected = {
            **asdict(trial.mission),
            "vehicle": trial.mission.vehicle_json(),
            "canopy_noise": trial.noise,
            "canopy_force_floor": trial.floor,
            "entry_models": EntryModels.BOTH,
            "profile_noise": True,
            "blind": True,
            "adaptive_intervals": True,
            "algorithm": "ekf",
            "square_root": False,
        }
        expected.pop("canopy_profile")
        profile = trial.mission.canopy_profile
        if str(trace.get("canopy_profile", "")) != (
            profile.to_json() if profile else ""
        ):
            raise ValueError(f"{trial.path} has a different canopy profile")
        for key, value in expected.items():
            if key == "vehicle" and not value and key not in trace:
                continue  # Older archives used the original preset.
            if (
                0.0
                if key == "star_min_altitude_m" and key not in trace
                else trace[key].item()
            ) != value:
                raise ValueError(f"{trial.path} has unexpected {key}")
        if (
            bool(trace.get("adaptive_canopy", False)) != trial.adaptive
            or bool(trace.get("coupled_canopy", False)) != trial.coupled
            or bool(trace.get("early_entry", False)) != trial.early_entry
            or str(trace.get("schedule", "standard")) != "standard"
            or str(trace.get("noise_profile", "")) != ""
            or "chute/inflating" not in trace["modes"]
        ):
            raise ValueError(f"{trial.path} has a different canopy policy")
    return score(trial.path)


def _replay(trial: _Trial) -> FlightScore:
    run(
        trial.mission,
        trace=trial.path,
        entry_models=EntryModels.BOTH,
        blind=True,
        early_entry=trial.early_entry,
        profile_noise=True,
        adaptive_intervals=True,
        estimate_inflation=True,
        competing_canopy=True,
        adaptive_canopy=trial.adaptive,
        coupled_canopy=trial.coupled,
        canopy_noise=trial.noise,
        canopy_force_floor=trial.floor,
    )
    return score(trial.path)


@dataclass(frozen=True, slots=True, kw_only=True)
class _Summary:
    flights: int
    wins: int
    expected_mass: float
    velocity_rms: float
    nees: float
    handoff_nees: float
    settled_nees: float
    worst_nees: float
    coverage: float
    nis: float


def _summarize(rows: Sequence[FlightScore]) -> _Summary:
    return _Summary(
        flights=len(rows),
        wins=sum(r.winner == _EXPECTED[r.stress] for r in rows),
        expected_mass=fmean(r.expected_mass for r in rows),
        velocity_rms=fmean(r.velocity_rms for r in rows),
        nees=fmean(r.nees for r in rows),
        handoff_nees=fmean(r.handoff_nees for r in rows),
        settled_nees=fmean(r.settled_nees for r in rows),
        worst_nees=max(r.peak_nees for r in rows),
        coverage=fmean(r.coverage for r in rows),
        nis=fmean(r.nis for r in rows),
    )


def _main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--seed", type=int, default=127)
    parser.add_argument("--blocks", type=int, default=4)
    parser.add_argument("--workers", type=int, default=1)
    sampling = parser.add_mutually_exclusive_group()
    sampling.add_argument(
        "--stratified-canopy",
        action="store_true",
        help="Balance wind directions and match gust and swing frequencies across blocks",
    )
    sampling.add_argument(
        "--randomize-canopy",
        action="store_true",
        help="Draw a shared wind spectrum and damped swing per block",
    )
    parser.add_argument("--early-entry", action="store_true")
    parser.add_argument("--case", type=CanopyStress, choices=list(CanopyStress))
    parser.add_argument("--adaptive-canopy", action="store_true")
    parser.add_argument(
        "--coupled-canopy",
        action="store_true",
        help="Include adaptive switching with coupled IMU evidence",
    )
    parser.add_argument(
        "--score-only",
        action="store_true",
        help="Verify and score an existing complete set of traces",
    )
    parser.add_argument("--canopy-noise", type=float, default=1e-5)
    parser.add_argument("--canopy-force-floor", type=float, default=0.003)
    parser.add_argument(
        "--star-min-altitude-m",
        type=float,
        default=Mission().star_min_altitude_m,
        help="Minimum altitude for simulated star fixes in meters (default 80000)",
    )
    args = parser.parse_args()
    trials = [
        _Trial(
            mission=m,
            directory=args.directory,
            adaptive=args.adaptive_canopy or args.coupled_canopy,
            early_entry=args.early_entry,
            coupled=args.coupled_canopy,
            noise=args.canopy_noise,
            floor=args.canopy_force_floor,
        )
        for m in design(
            seed=args.seed,
            star_min_altitude_m=args.star_min_altitude_m,
            blocks=args.blocks,
            randomize_canopy=args.randomize_canopy,
            stratified=args.stratified_canopy,
        )
        if args.case is None or m.canopy_stress == args.case
    ]
    if args.score_only:
        rows = list(map(_existing, trials))
    elif any(t.path.exists() for t in trials):
        parser.error("choose a fresh output directory to preserve existing traces")
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(_replay, trials))
    print(
        dumps(
            {
                "seed": args.seed,
                "canopy_profiles": {
                    str(t.mission.seed): asdict(t.mission.canopy_profile)
                    for t in trials
                    if t.mission.canopy_profile
                },
                "stratified_canopy": args.stratified_canopy,
                "adaptive_canopy": args.adaptive_canopy or args.coupled_canopy,
                "coupled_canopy": args.coupled_canopy,
                "canopy_noise": args.canopy_noise,
                "canopy_force_floor": args.canopy_force_floor,
                "early_entry": args.early_entry,
                "flights": [
                    {**asdict(r), "navigation": asdict(evaluate(t.path))}
                    for r, t in zip(rows, trials, strict=True)
                ],
                "overall": asdict(_summarize(rows)),
                "summary": {
                    s: asdict(_summarize([r for r in rows if r.stress == s]))
                    for s in dict.fromkeys(r.stress for r in rows)
                },
            },
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    _main()
