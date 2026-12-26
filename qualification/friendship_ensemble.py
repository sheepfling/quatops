"""Paired full-flight IMU and return-model sensitivity trials."""

from argparse import ArgumentParser
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from enum import StrEnum
from json import dumps
from math import hypot, log1p, sqrt
from statistics import fmean
from typing import ClassVar

import numpy as np
from imu_error_model import AxisConfig, ImuConfig, ImuModel
from numpy.random import SeedSequence, default_rng
from scipy.spatial.transform import Rotation

from quatops.python import hamilton
from quatops_estimation.ensemble import Consistency, summary
from quatops_estimation.eskf import Nominal
from quatops_estimation.measurements import MeasurementModel

from . import friendship as flight
from ._imu_study import score
from .friendship import (
    CANOPY_DRAG,
    CHANGE_START,
    DRAG_BAND,
    PULSE_END,
    Conditions,
    DragModel,
    Phase,
    Profile,
)

__all__ = [
    "Canopy",
    "Case",
    "Endpoint",
    "Statistics",
    "Study",
    "Switch",
    "Tracking",
    "Trial",
    "compare",
    "compare_drag",
    "run_case",
]

_GYRO_BIAS, _GYRO_WALK, _GYRO_DENSITY = 1e-5, 1e-8, 2e-5
_ACCEL_BIAS, _ACCEL_WALK, _ACCEL_DENSITY = 0.02, 5e-5, 0.01
_IMU = ImuConfig(
    accelerometer=AxisConfig(
        turn_on_bias_std=_ACCEL_BIAS,
        bias_std=_ACCEL_WALK,
        white_noise_density=_ACCEL_DENSITY,
    ),
    gyroscope=AxisConfig(
        turn_on_bias_std=_GYRO_BIAS,
        bias_std=_GYRO_WALK,
        white_noise_density=_GYRO_DENSITY,
    ),
)
_FIX_STD = np.repeat([3.0, 0.15], 3)
_FIX_COV = np.diag(_FIX_STD**2)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class _SpecificForce(MeasurementModel):
    # Only gravity-only coast and constant body thrust compete here.
    dimension: ClassVar[int] = 3
    reading: np.ndarray
    dt: float

    def residual(self, point: Nominal) -> np.ndarray:
        error = self.reading - point.accel_bias
        params = point.parameters
        if "mass_kg" in params:
            thrust = np.array([params[f"thrust_{axis}"] for axis in "xyz"])
            # Interval average of reciprocal mass at 1 kg/s, given end mass.
            error -= thrust * (log1p(self.dt / params["mass_kg"]) / self.dt)
        return error


class Switch(StrEnum):
    """Competing hypotheses scored during return."""

    IGNITION = "ignition"
    CUTOFF = "cutoff"
    DRAG = "drag"
    DEPLOYMENT = "deployment"


_TARGET = {
    Switch.IGNITION: Phase.RETRO,
    Switch.CUTOFF: Phase.COAST,
    Switch.DRAG: Phase.ENTRY,
    Switch.DEPLOYMENT: Phase.CHUTE,
}


def _window(epoch: flight._Epoch) -> Switch | None:
    if epoch.phase == Phase.RETRO:
        return Switch.IGNITION
    if epoch.phase == Phase.ENTRY:
        return Switch.CUTOFF if epoch.available else Switch.DRAG
    if epoch.phase == Phase.CHUTE:
        return Switch.DEPLOYMENT
    return None


@dataclass(frozen=True, slots=True, kw_only=True)
class Endpoint:
    """Last available fix in a phase, with posterior error norms."""

    pv_nees: float
    attitude_nees: float
    pv_nis: float
    position_m: float
    velocity_m_s: float
    drag_coefficient: float | None = None
    drag_weights: dict[str, float] | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class Canopy:
    """Common-window tracking scores and pointwise diagnostics at matched ages."""

    position_rmse_m: float
    velocity_rmse_m_s: float
    drag_rmse_pct: float
    outside_s: float
    at_42_s: Endpoint
    at_80_s: Endpoint
    at_82_s: Endpoint
    at_120_s: Endpoint
    recovery_s: float | None


def _canopy(samples: Mapping[float, Endpoint], conditions: Conditions) -> Canopy:
    # The canopy cadence is 0.5 s until the final partial step.
    position = velocity = drag = outside = 0.0
    run = 0
    recovery = None
    stop = 200
    if stop not in samples:
        raise ValueError("canopy replay must cover 200 seconds")
    for tick in range(int(2 * CHANGE_START) + 1, 2 * stop + 1):
        age = tick / 2
        sample = samples[age]
        estimate = sample.drag_coefficient
        scale = 1.0 if estimate is None else estimate / CANOPY_DRAG
        actual = conditions.density_scale * conditions.profile.multiplier(
            age - 0.5, 0.5
        )
        error = 100 * (scale / actual - 1)
        position += sample.position_m**2
        velocity += sample.velocity_m_s**2
        drag += error**2
        if not 1 - DRAG_BAND <= scale <= 1 + DRAG_BAND:
            outside += 0.5
        if conditions.profile == Profile.PULSE and age > PULSE_END and recovery is None:
            run = run + 1 if abs(error) <= 1.0 else 0
            if run == 10:
                recovery = age - PULSE_END
    count = (stop - CHANGE_START) * 2
    return Canopy(
        position_rmse_m=sqrt(position / count),
        velocity_rmse_m_s=sqrt(velocity / count),
        drag_rmse_pct=sqrt(drag / count),
        outside_s=outside,
        at_42_s=samples[CHANGE_START + 2],
        at_80_s=samples[PULSE_END],
        at_82_s=samples[PULSE_END + 2],
        at_120_s=samples[120.0],
        recovery_s=recovery,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class Trial:
    """One continuous flight, with missing detections recorded as None."""

    index: int
    conditions: Conditions
    endpoints: dict[Phase, Endpoint]
    delays_s: dict[Switch, float | None]
    premature_canopy: bool
    canopy: Canopy | None = None


def _gravity(point: flight._Point) -> np.ndarray:
    return -flight._MU * point.position / hypot(*point.position) ** 3


class Case(StrEnum):
    """Matched pulse-flight comparisons, one change per case."""

    DISCRETE = "discrete"
    CONTINUOUS = "continuous"
    SLOW = "slow"
    LOW_NOISE = "low-noise"
    SPARSE = "sparse"


def _trial(
    seed: int,
    index: int,
    varied: bool,
    drag: DragModel,
    profile: Profile = Profile.STEADY,
    *,
    orbits: int = 3,
    case: Case = Case.DISCRETE,
) -> Trial:
    sensor, fix, density, thrust, mass = SeedSequence(seed, spawn_key=(index,)).spawn(5)
    conditions = (
        Conditions(
            profile=profile,
            orbits=orbits,
            density_scale=float(default_rng(density).uniform(0.95, 1.05)),
            thrust_n=float(default_rng(thrust).uniform(4950, 5050)),
            mass_kg=float(default_rng(mass).uniform(1490, 1510)),
        )
        if varied
        else Conditions(profile=profile, orbits=orbits)
    )
    rng = default_rng(fix)
    imu = ImuModel(_IMU, rng=default_rng(sensor))
    velocity = np.zeros(3)
    imu.measure(0.0, velocity, np.eye(3))
    rates = (
        None
        if case == Case.DISCRETE
        else flight.FlightRates(drag=0.01 if case == Case.SLOW else 0.04)
    )
    bank = flight._initial(
        drag=drag,
        accel_std=_ACCEL_BIAS,
        gyro_std=_GYRO_BIAS,
        air_noise=0.0025 if case == Case.LOW_NOISE else 0.005,
    )
    previous = flight._ascent(0.0)
    seconds = 0.0
    endpoints: dict[Phase, Endpoint] = {}
    delays: dict[Switch, float | None] = dict.fromkeys(Switch)
    elapsed = dict.fromkeys(Switch, 0.0)
    premature = False
    samples: dict[float, Endpoint] = {}
    age = 0.0
    for epoch in flight._history(conditions):
        truth, dt = epoch.truth, epoch.dt
        seconds += dt
        rotation = Rotation.from_rotvec([0.0, 0.0, truth.angle])
        if epoch.phase != Phase.COAST:
            velocity = (
                velocity
                + (truth.velocity - previous.velocity)
                - dt / 2 * (_gravity(previous) + _gravity(truth))
            )
        previous = truth
        sample = imu.measure(seconds, velocity, rotation.as_matrix())
        active = flight._eligible(bank, epoch.available)
        bank = flight._predict(
            bank,
            available=active,
            dt=dt,
            boost=epoch.boost,
            rates=rates,
            gyro=sample.angular_rate,
            gyro_std=_GYRO_DENSITY / sqrt(dt),
            gyro_walk_std=_GYRO_WALK,
            accel_walk_std=_ACCEL_WALK,
        )
        if set(active) <= {Phase.COAST, Phase.RETRO}:
            bank = bank.update(
                _SpecificForce(
                    reading=np.asarray(sample.acceleration),
                    dt=dt,
                    covariance=np.eye(3) * _ACCEL_DENSITY**2 / dt,
                )
            )
        if epoch.fix:
            pv = np.concatenate([truth.position, truth.velocity])
            observation = pv + rng.normal(size=6) * _FIX_STD
            if epoch.phase == Phase.CHUTE:
                age += dt
            prior = bank.estimate()
            innovation = observation - np.concatenate([prior.position, prior.velocity])
            # Hold out alternate canopy fixes during the scoring window.
            # Draw their errors anyway to preserve paired streams.
            if case == Case.SPARSE and 0 < age <= 200 and age % 1 != 0:
                state = prior
            else:
                bank = bank.observe_position(observation[:3], std=3.0).observe_velocity(
                    observation[3:], std=0.15
                )
                state = bank.estimate()
            error = pv - np.concatenate([state.position, state.velocity])
            estimate = Rotation.from_quat(hamilton.to_xyzw(state.attitude))
            members = [
                m
                for m in bank.modes
                if flight._phase(m) == epoch.phase and "drag" in m.state.parameters
            ]
            total = sum(m.probability for m in members)
            if members and not total and epoch.phase == Phase.CHUTE:
                raise ArithmeticError("no canopy probability for drag scoring")
            endpoints[epoch.phase] = Endpoint(
                drag_coefficient=(
                    bank.parameter("drag", state_group=epoch.phase).mean
                    if len(members) > 1
                    else members[0].state.parameters["drag"]
                )
                if total
                else None,
                drag_weights={m.name: m.probability / total for m in members}
                if total and len(members) > 1
                else None,
                pv_nis=score(innovation, prior.covariance[:6, :6] + _FIX_COV),
                pv_nees=score(error, state.covariance[:6, :6]),
                attitude_nees=score(
                    (estimate.inv() * rotation).as_rotvec(), state.covariance[6:9, 6:9]
                ),
                position_m=hypot(*error[:3]),
                velocity_m_s=hypot(*error[3:]),
            )
            if epoch.phase == Phase.CHUTE:
                samples[age] = endpoints[epoch.phase]
        switch = _window(epoch)
        if switch is not None:
            elapsed[switch] += dt
            weights = dict.fromkeys(Phase, 0.0)
            for mode in bank.modes:
                weights[flight._phase(mode)] += mode.probability
            if switch == Switch.DRAG and weights[Phase.CHUTE] >= 0.9:
                premature = True
            if switch == Switch.DRAG and Phase.COAST not in active:
                continue
            target = _TARGET[switch]
            if (
                len(active) > 1
                and target in active
                and delays[switch] is None
                and weights[target] >= 0.9
            ):
                delays[switch] = elapsed[switch]
    return Trial(
        index=index,
        conditions=conditions,
        endpoints=endpoints,
        delays_s=delays,
        premature_canopy=premature,
        canopy=_canopy(samples, conditions) if samples else None,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class Statistics:
    """Across-trial consistency at a single phase endpoint."""

    pv_nees: Consistency
    attitude_nees: Consistency
    pv_nis: Consistency


@dataclass(frozen=True, slots=True, kw_only=True)
class Tracking:
    """Means of per-flight scores and consistency across independent flights."""

    position_rmse_m: float
    velocity_rmse_m_s: float
    drag_rmse_pct: float
    outside_s: float
    at_42_s: Statistics
    at_80_s: Statistics
    at_82_s: Statistics
    at_120_s: Statistics
    recoveries: int | None


def _statistics(rows: Sequence[Endpoint]) -> Statistics:
    return Statistics(
        pv_nees=summary([r.pv_nees for r in rows], 6),
        attitude_nees=summary([r.attitude_nees for r in rows], 3),
        pv_nis=summary([r.pv_nis for r in rows], 6),
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class Study:
    """Independent flights for one return scenario."""

    trials: list[Trial]
    consistency: dict[Phase, Statistics]
    detections: dict[Switch, int]
    tracking: Tracking | None = None


def _study(trials: list[Trial]) -> Study:
    stats = {
        phase: _statistics([t.endpoints[phase] for t in trials]) for phase in Phase
    }
    rows = [t.canopy for t in trials if t.canopy is not None]
    tracking = None
    if rows:
        if len(rows) != len(trials):
            raise ValueError("incomplete canopy results")
        tracking = Tracking(
            position_rmse_m=fmean(r.position_rmse_m for r in rows),
            velocity_rmse_m_s=fmean(r.velocity_rmse_m_s for r in rows),
            drag_rmse_pct=fmean(r.drag_rmse_pct for r in rows),
            outside_s=fmean(r.outside_s for r in rows),
            at_42_s=_statistics([r.at_42_s for r in rows]),
            at_80_s=_statistics([r.at_80_s for r in rows]),
            at_82_s=_statistics([r.at_82_s for r in rows]),
            at_120_s=_statistics([r.at_120_s for r in rows]),
            recoveries=sum(r.recovery_s is not None for r in rows)
            if trials[0].conditions.profile == Profile.PULSE
            else None,
        )
    return Study(
        trials=trials,
        tracking=tracking,
        consistency=stats,
        detections={s: sum(t.delays_s[s] is not None for t in trials) for s in Switch},
    )


def compare(
    *,
    seed: int = 41,
    trials: int = 4,
    first_trial: int = 0,
    orbits: int = 3,
    drag: DragModel = DragModel.FIXED,
) -> dict[str, Study]:
    """Pair nominal and independently perturbed returns by trial index."""
    if trials < 1 or first_trial < 0:
        raise ValueError("expected positive trials and nonnegative first_trial")
    drag = DragModel(drag)
    return {
        name: _study(
            [
                _trial(seed, i, varied, drag, orbits=orbits)
                for i in range(first_trial, first_trial + trials)
            ]
        )
        for name, varied in [("nominal", False), ("varied", True)]
    }


def compare_drag(
    *,
    profile: Profile,
    orbits: int = 3,
    seed: int = 41,
    trials: int = 4,
    first_trial: int = 0,
) -> dict[DragModel, Study]:
    """Replay each perturbed flight under each drag assumption."""
    profile = Profile(profile)
    if trials < 1 or first_trial < 0:
        raise ValueError("expected positive trials and nonnegative first_trial")
    return {
        model: _study(
            [
                _trial(seed, i, True, model, profile, orbits=orbits)
                for i in range(first_trial, first_trial + trials)
            ]
        )
        for model in DragModel
    }


def run_case(
    *,
    case: Case,
    orbits: int = 3,
    seed: int = 1907,
    first_trial: int = 0,
    trials: int = 24,
) -> Study:
    """Score the full IMM on independent pulse flights with paired noise streams."""
    if trials < 1 or first_trial < 0:
        raise ValueError("expected positive trials and nonnegative first_trial")
    case = Case(case)
    return _study(
        [
            _trial(
                seed, i, True, DragModel.IMM, Profile.PULSE, case=case, orbits=orbits
            )
            for i in range(first_trial, first_trial + trials)
        ]
    )


def _main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--first-trial", type=int, default=0)
    parser.add_argument("--trials", type=int, default=4)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--case", type=Case, choices=list(Case))
    group.add_argument("--profile", type=Profile, choices=list(Profile))
    group.add_argument(
        "--drag", type=DragModel, choices=list(DragModel), default=DragModel.FIXED
    )
    parser.add_argument("--orbits", type=int, choices=flight.ORBIT_COUNTS, default=3)
    args = parser.parse_args()
    if args.case is not None:
        suite = run_case(
            case=args.case,
            seed=args.seed,
            first_trial=args.first_trial,
            orbits=args.orbits,
            trials=args.trials,
        )
        print(
            dumps(
                {"case": args.case, "seed": args.seed, "study": asdict(suite)},
                allow_nan=False,
                indent=2,
            )
        )
        return
    if args.profile is None:
        reports = compare(
            seed=args.seed,
            first_trial=args.first_trial,
            orbits=args.orbits,
            trials=args.trials,
            drag=args.drag,
        )
        study = {
            "drag": args.drag,
            **{name: asdict(report) for name, report in reports.items()},
        }
    else:
        models = compare_drag(
            seed=args.seed,
            first_trial=args.first_trial,
            orbits=args.orbits,
            trials=args.trials,
            profile=args.profile,
        )
        study = {
            "profile": args.profile,
            **{model: asdict(report) for model, report in models.items()},
        }
    print(
        dumps(
            {
                "seed": args.seed,
                **study,
            },
            allow_nan=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    _main()
