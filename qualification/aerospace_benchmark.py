"""Paired CSAC, VTC CVAC and IMM predictions through a synthetic flight."""

from argparse import ArgumentParser
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from functools import partial
from json import dumps
from math import exp, sqrt
from statistics import median
from time import perf_counter_ns

import numpy as np
from numpy.random import SeedSequence, default_rng
from scipy.integrate import solve_ivp

from qualification import _imu_study as study
from quatops_estimation import eskf
from quatops_estimation.aerodynamics import Aerodynamics
from quatops_estimation.ensemble import Consistency, summary
from quatops_estimation.imm import Bank, Mode
from quatops_estimation.inference import Rule

__all__ = ["Lane", "Phase", "Result", "compare"]

_DT = 0.1
_STEPS = 12
_INITIAL = np.array([36.0, 22.0, 0.0])
_DRAG = 0.002
_SWITCH = np.array([[0.97, 0.03], [0.03, 0.97]])
_SINGLE = np.eye(1)


class Phase(StrEnum):
    """Ordered synthetic regimes with continuous velocity across boundaries."""

    BOOST = "boost"
    COAST = "coast"
    ENTRY = "entry"
    RECOVERY = "recovery"


class Lane(StrEnum):
    """Fixed hypotheses and their interacting pair."""

    CSAC = "csac"
    CVAC = "cvac"
    IMM = "imm"


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class _Sample:
    phase: Phase
    scalar: Aerodynamics
    vector: Aerodynamics
    velocity: np.ndarray


def _advance(
    v: np.ndarray, density: float, external: np.ndarray, turning: bool
) -> np.ndarray:
    # Independent continuous-time oracle in cylindrical velocity coordinates.
    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        x, y_axis, z = y
        speed = np.linalg.norm(y)
        horizontal = np.hypot(x, y_axis)
        drag = -_DRAG * speed * y
        if turning:
            transverse = np.array([-y_axis, x, 0.0]) / horizontal
            climb = np.array([-x * z, -y_axis * z, horizontal**2]) / (
                horizontal * speed
            )
            drag += speed**2 * (0.0012 * transverse + 0.0008 * climb)
        return external + density * drag

    solution = solve_ivp(rhs, (0.0, _DT), v, method="DOP853", rtol=1e-12, atol=1e-13)
    if not solution.success:
        raise ArithmeticError(solution.message)
    return solution.y[:, -1]


def _profile() -> list[_Sample]:
    v = _INITIAL
    samples: list[_Sample] = []
    for phase in Phase:
        for k in range(_STEPS):
            density = 1.2
            external = (0.0, 0.0, -2.0)
            if phase == Phase.BOOST:
                density *= exp(-k * _DT / 5)
                external = (1.0, 0.0, 4.0)
            elif phase == Phase.COAST:
                density = 0.0
            elif phase == Phase.ENTRY:
                density *= (k + 1) / _STEPS
            v = _advance(v, density, np.asarray(external), phase == Phase.ENTRY)
            scalar = Aerodynamics.csac(
                coefficient=_DRAG, density=density, external_acceleration=external
            )
            vector = Aerodynamics.cvac(
                coefficient=(-_DRAG, 0.0, 0.0),
                frame="vtc",
                density=density,
                external_acceleration=external,
            )
            samples.append(
                _Sample(phase=phase, scalar=scalar, vector=vector, velocity=v)
            )
    return samples


def _start(nav: eskf.State, sample: _Sample, lane: Lane, algorithm: Rule) -> Bank:
    def mode(name: Lane, model: Aerodynamics, prior: np.ndarray) -> Mode:
        enter = partial(model.initialize, prior=prior)
        return Mode(
            name=name,
            model=model,
            state=enter(nav),
            enter=enter,
            algorithm=algorithm,
            probability=0.5 if lane == Lane.IMM else 1.0,
        )

    modes: list[Mode] = []
    if lane != Lane.CVAC:
        modes.append(mode(Lane.CSAC, sample.scalar, np.diag([0.00032**2])))
    if lane != Lane.CSAC:
        modes.append(
            mode(Lane.CVAC, sample.vector, np.diag([0.00032**2, 0.0012**2, 0.0012**2]))
        )
    return Bank(modes=tuple(modes))


@dataclass(frozen=True, slots=True, kw_only=True)
class Result:
    """Phase velocity scores, terminal mode weight and median filter time per phase."""

    algorithm: Rule
    lane: Lane
    phase: Phase
    prior_rmse_m_s: float
    terminal_nees: Consistency
    terminal_nis: Consistency | None
    cvac_probability: float | None
    peak_velocity_condition: float
    median_ms: float


@dataclass(frozen=True, slots=True, kw_only=True)
class _Score:
    mse: float
    nees: float
    nis: float | None
    probability: float | None
    condition: float
    ms: float


def _run(
    nav: eskf.State,
    profile: Sequence[_Sample],
    readings: np.ndarray,
    lane: Lane,
    algorithm: Rule,
) -> dict[Phase, _Score]:
    bank = _start(nav, profile[0], lane, algorithm)
    result: dict[Phase, _Score] = {}
    elapsed = 0
    squared = peak = 0.0
    r = study.VELOCITY_STD**2 * np.eye(3)
    for i, (sample, reading) in enumerate(zip(profile, readings, strict=True), 1):
        # Only the prescribed environment changes. Self-transitions retain
        # the estimated coefficient and its joint covariance throughout.
        bank = Bank(
            modes=tuple(
                replace(
                    m, model=sample.scalar if m.name == Lane.CSAC else sample.vector
                )
                for m in bank.modes
            )
        )
        start = perf_counter_ns()
        predicted = bank.predict(
            transition=_SWITCH if lane == Lane.IMM else _SINGLE,
            dt=_DT,
            gyro=(0.0, 0.0, 0.0),
            gyro_std=0.0,
            gyro_walk_std=0.0,
            accel_walk_std=0.0,
        )
        bank = (
            predicted
            if sample.phase == Phase.COAST
            else predicted.observe_velocity(reading, std=study.VELOCITY_STD)
        )
        elapsed += perf_counter_ns() - start
        prior = predicted.estimate()
        error = sample.velocity - prior.velocity
        squared += float(error @ error)
        posterior = bank.estimate()
        p = posterior.covariance[3:6, 3:6]
        np.linalg.cholesky(p)
        peak = max(peak, float(np.linalg.cond(p)))
        if i % _STEPS == 0:
            result[sample.phase] = _Score(
                mse=squared / _STEPS,
                nees=study.score(sample.velocity - posterior.velocity, p),
                nis=None
                if sample.phase == Phase.COAST
                else study.score(
                    reading - prior.velocity, prior.covariance[3:6, 3:6] + r
                ),
                probability=bank.modes[1].probability if lane == Lane.IMM else None,
                condition=peak,
                ms=elapsed / 1e6,
            )
            elapsed = 0
            peak = squared = 0.0
    return result


def compare(
    *,
    trials: int = 3,
    seed: int = 2027,
    first_trial: int = 0,
    algorithms: Sequence[Rule] = ("ekf", "ckf", "ukf", "hybrid"),
) -> list[Result]:
    """Compare identical initial estimates and fixes across all selected lanes."""
    if (
        type(trials) is not int
        or trials < 1
        or any(type(i) is not int or i < 0 for i in (first_trial, seed))
    ):
        raise ValueError(
            "expected positive trials and nonnegative seed and first_trial"
        )
    if not algorithms or len(set(algorithms)) != len(algorithms):
        raise ValueError("expected distinct algorithms")
    profile = _profile()
    truth = np.array([s.velocity for s in profile])
    results: dict[Rule, dict[Lane, list[dict[Phase, _Score]]]] = {
        rule: {lane: [] for lane in Lane} for rule in algorithms
    }
    for i in range(first_trial, first_trial + trials):
        rng = default_rng(SeedSequence(seed, spawn_key=(i,)))
        nav = study.navigation_initial(rng, velocity=_INITIAL)
        readings = truth + rng.normal(0.0, study.VELOCITY_STD, truth.shape)
        # Rotate execution order without consuming measurement draws.
        for offset in range(len(algorithms)):
            algorithm = algorithms[(i + offset) % len(algorithms)]
            for lane in Lane:
                try:
                    results[algorithm][lane].append(
                        _run(nav, profile, readings, lane, algorithm)
                    )
                except Exception as exc:
                    exc.add_note(
                        f"{lane} {algorithm} --seed {seed} --first-trial {i} --trials 1"
                    )
                    raise
    rows: list[Result] = []
    for algorithm, lanes in results.items():
        for lane, runs in lanes.items():
            for phase in Phase:
                scores = [run[phase] for run in runs]
                nis = [s.nis for s in scores if s.nis is not None]
                probabilities = [
                    s.probability for s in scores if s.probability is not None
                ]
                rows.append(
                    Result(
                        algorithm=algorithm,
                        lane=lane,
                        phase=phase,
                        prior_rmse_m_s=sqrt(float(np.mean([s.mse for s in scores]))),
                        terminal_nees=summary([s.nees for s in scores], 3),
                        terminal_nis=summary(nis, 3) if nis else None,
                        cvac_probability=float(np.mean(probabilities))
                        if probabilities
                        else None,
                        peak_velocity_condition=max(s.condition for s in scores),
                        median_ms=median(s.ms for s in scores),
                    )
                )
    return rows


def _main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--first-trial", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--table", action="store_true")
    args = parser.parse_args()
    rows = compare(trials=args.trials, seed=args.seed, first_trial=args.first_trial)
    if not args.table:
        print(
            dumps(
                {
                    "seed": args.seed,
                    "trials": args.trials,
                    "first_trial": args.first_trial,
                    "results": [asdict(r) for r in rows],
                },
                allow_nan=False,
                indent=2,
            )
        )
        return
    print(f"seed={args.seed} first_trial={args.first_trial} trials={args.trials}")
    print(
        "rule    model phase     RMSE m/s    NEES      NIS   P(CVAC)  cond(V)      ms"
    )
    for row in rows:
        nis = f"{row.terminal_nis.mean:.2f}" if row.terminal_nis else "-"
        prob = (
            f"{row.cvac_probability:.3f}" if row.cvac_probability is not None else "-"
        )
        print(
            f"{row.algorithm:7} {row.lane:5} {row.phase:9} {row.prior_rmse_m_s:8.4f} {row.terminal_nees.mean:8.2f} {nis:>8} {prob:>8} {row.peak_velocity_condition:8.2f} {row.median_ms:7.2f}"
        )


if __name__ == "__main__":
    _main()
