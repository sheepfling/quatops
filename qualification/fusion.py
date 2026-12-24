"""Paired multi-rate IMU, GPS and star-tracker replay with a separate fault scenario."""

from argparse import ArgumentParser
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from importlib.metadata import version
from json import dumps
from math import sqrt
from platform import python_version
from statistics import median
from time import perf_counter_ns
from typing import Literal

import numpy as np
from numpy.random import SeedSequence, default_rng
from scipy.spatial.transform import Rotation

from qualification import _imu_study as study
from qualification._imu_study import Consistency
from quatops.python import hamilton
from quatops_estimation import eskf, filtering, mixture
from quatops_estimation.inference import (
    Estimate,
    Observation,
    Partition,
    ProcessModel,
    Rule,
    Update,
)
from quatops_estimation.measurements import GpsPosition, StarTracker

__all__ = [
    "EpochTrace",
    "Method",
    "ModeDecision",
    "Report",
    "Result",
    "Scenario",
    "WorstPosition",
    "compare",
]

type Method = Rule | Literal["imm"]
type _Mode = mixture.Hypothesis[eskf.Nominal, _Input, Observation[eskf.Nominal]]
type _Bank = mixture.Bank[eskf.Nominal, _Input, Observation[eskf.Nominal]]
_METHODS: tuple[Method, ...] = ("ekf", "ckf", "ukf", "hybrid", "imm")
_DT = 0.1
_STEPS = 20
_ACCEL = np.array([0.8, -0.3, 0.2])
_GPS = np.diag([0.2, 0.2, 0.4])
_STAR = np.diag([0.005, 0.005, 0.01])
_GATE = 16.27


class Scenario(StrEnum):
    """Reproducible changes to motion, prior, sensor calibration or availability."""

    CLEAN = "clean"
    FAULT = "fault"
    MANEUVER = "maneuver"
    OVERCONFIDENT = "overconfident"
    WIDE = "wide"
    ALIGNED = "aligned"
    SCALE = "scale"
    THIN = "thin"
    OUTAGE = "outage"

    @property
    def steps(self) -> int:
        """Number of IMU intervals."""
        return 60 if self is Scenario.OUTAGE else _STEPS

    @property
    def gate(self) -> float | None:
        """Apply the same gate to both sides of the initialization comparison."""
        return (
            _GATE
            if self
            in (Scenario.FAULT, Scenario.OVERCONFIDENT, Scenario.WIDE, Scenario.ALIGNED)
            else None
        )

    def missing(self, i: int) -> bool:
        """Return whether external aiding is unavailable at this epoch."""
        return (self is Scenario.FAULT and 6 <= i <= 12) or (
            self is Scenario.OUTAGE and 5 < i <= 45
        )


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class _Truth:
    position: np.ndarray
    velocity: np.ndarray
    rotation: Rotation


def _trajectory(case: Scenario) -> list[_Truth]:
    # Piecewise constant world acceleration and body rates, with no
    # filter dynamics or estimated state in the reference integration.
    p = np.zeros(3)
    v = np.zeros(3)
    r = Rotation.identity()
    result = []
    for i in range(case.steps):
        t = (i + 1) * _DT
        if case is Scenario.MANEUVER:
            phase = i // 5
            a = np.array(
                [
                    [12.0, -5.0, 3.0],
                    [-9.0, 14.0, -6.0],
                    [4.0, -17.0, 9.0],
                    [-7.0, 8.0, -4.0],
                ]
            )[phase]
            rate = np.array(
                [[3.0, 0.0, 1.0], [0.0, -4.0, 1.0], [1.0, 1.0, -3.0], [-2.0, 3.0, 0.0]]
            )[phase]
            p = p + v * _DT + 0.5 * a * _DT**2
            v = v + a * _DT
            r = r * Rotation.from_rotvec(rate * _DT)
        else:
            p = 0.5 * t * t * _ACCEL
            v = t * _ACCEL
            r = Rotation.from_rotvec(t * study.RATE)
        result.append(_Truth(position=p, velocity=v, rotation=r))
    return result


def _initial(
    base: eskf.State, case: Scenario, alignment: SeedSequence
) -> Estimate[eskf.Nominal]:
    if case is Scenario.ALIGNED:
        # Independent t=0 tracker reading. No reuse at the next observation.
        rotation = Rotation.from_rotvec(_STAR @ default_rng(alignment).normal(size=3))
        p = base.covariance.copy()
        p[6:9, 6:9] = _STAR @ _STAR.T
        base = replace(
            base, attitude=hamilton.from_xyzw(rotation.as_quat()), covariance=p
        )
    initial = filtering.as_estimate(base)
    if case in (Scenario.OVERCONFIDENT, Scenario.WIDE):
        delta = np.zeros(15)
        delta[6] = np.deg2rad(45.0)
        factor = initial.factor.copy()
        if case is Scenario.WIDE:
            factor[6, 6] = 0.35
        return replace(initial, point=base.plus(delta), factor=factor)
    if case is Scenario.THIN:
        # Scale the actual vertical position error with its prior uncertainty.
        factor = initial.factor.copy()
        factor[2, 2] *= 1e-7
        x, y, z = base.position
        point = base.plus(np.zeros(15))
        return replace(
            initial, point=replace(point, position=(x, y, z * 1e-7)), factor=factor
        )
    return initial


@dataclass(frozen=True, slots=True, kw_only=True)
class _Input:
    force: eskf.SpecificForce
    gyro: hamilton.Vector


class _Inertial(ProcessModel[eskf.Nominal, _Input]):
    """Exercise public navigation primitives as a generic process consumer."""

    def propagate(
        self, point: eskf.Nominal, control: _Input, dt: float
    ) -> eskf.Nominal:
        step = hamilton.from_rotvec(dt * np.subtract(control.gyro, point.gyro_bias))
        return eskf.advance(point, control.force(point, dt), step)

    def _dynamics(
        self, point: eskf.Nominal, control: _Input, dt: float
    ) -> eskf.MotionDynamics:
        return eskf.motion_dynamics(
            point,
            translation=control.force(point, dt),
            gyro=control.gyro,
            dt=dt,
            gyro_std=study.GYRO_DENSITY / sqrt(dt),
            gyro_walk_std=study.BIAS_WALK,
            accel_walk_std=study.ACCEL_WALK,
        )

    def jacobian(self, point: eskf.Nominal, control: _Input, dt: float) -> np.ndarray:
        transition = self._dynamics(point, control, dt).transition
        assert transition is not None
        return transition

    def noise(self, point: eskf.Nominal, control: _Input, dt: float) -> np.ndarray:
        return self._dynamics(point, control, dt).noise

    def partition(self, point: eskf.Nominal) -> Partition:
        return Partition(
            nonlinear=(6, 7, 8, 12, 13, 14), linear=(0, 1, 2, 3, 4, 5, 9, 10, 11)
        )

    def linear_response(
        self,
        point: eskf.Nominal,
        control: _Input,
        dt: float,
        reference: eskf.Nominal,
        directions: np.ndarray,
    ) -> np.ndarray:
        # Only p, v and accelerometer bias vary at fixed rotation and rate.
        return self.jacobian(point, control, dt) @ directions


_MODEL = _Inertial()


def _rough(point: eskf.Nominal, control: _Input, dt: float) -> np.ndarray:
    return 4 * _MODEL.noise(point, control, dt)


def _bank(initial: Estimate[eskf.Nominal], method: Method) -> _Bank:
    mode = mixture.shared_mode(
        name="nominal",
        probability=1.0,
        state=initial,
        model=_MODEL,
        algorithm="ekf" if method == "imm" else method,
        noise=_MODEL.noise,
    )
    if method != "imm":
        return mixture.Bank(modes=(mode,))
    return mixture.Bank(
        modes=(
            replace(mode, probability=0.9),
            replace(mode, name="rough", probability=0.1, noise=_rough),
        )
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class _Epoch:
    truth: _Truth
    control: _Input
    gps: GpsPosition | None
    stars: StarTracker | None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class _Replay:
    case: Scenario
    initial: Estimate[eskf.Nominal]
    epochs: list[_Epoch]
    accel_bias: np.ndarray
    gyro_bias: np.ndarray


def _generate(seed: SeedSequence, case: Scenario = Scenario.CLEAN) -> _Replay:
    imu_seed, initial_seed, gps_seed, star_seed, alignment = seed.spawn(5)
    imu = study.navigation_imu(imu_seed)
    gps_rng, star_rng = default_rng(gps_seed), default_rng(star_seed)
    initial = _initial(
        study.navigation_initial(default_rng(initial_seed)), case, alignment
    )
    imu.measure(0.0, np.zeros(3), np.eye(3))
    epochs = []
    for i, truth in enumerate(_trajectory(case), 1):
        t = i * _DT
        rotation = truth.rotation
        sample = imu.measure(
            t,
            truth.velocity + t * study.UP
            if case is Scenario.MANEUVER
            else t * (_ACCEL + study.UP),
            rotation.as_matrix(),
        )
        control = _Input(
            force=eskf.SpecificForce(
                accel=tuple(
                    np.asarray(sample.acceleration)
                    * (1.05 if case is Scenario.SCALE else 1.0)
                ),
                gravity=(0.0, 0.0, -9.81),
                accel_std=study.ACCEL_DENSITY / sqrt(_DT),
            ),
            gyro=tuple(sample.angular_rate),
        )
        gps = None
        stars = None
        if i % 5 == 0:
            position = truth.position + _GPS @ gps_rng.normal(size=3)
            gps = GpsPosition(position=tuple(position), covariance=_GPS @ _GPS.T)
        if i % 2 == 0:
            attitude = rotation * Rotation.from_rotvec(_STAR @ star_rng.normal(size=3))
            stars = StarTracker(
                attitude=hamilton.from_xyzw(attitude.as_quat()),
                covariance=_STAR @ _STAR.T,
            )
        epochs.append(_Epoch(truth=truth, control=control, gps=gps, stars=stars))
    snapshot = imu.snapshot()
    return _Replay(
        case=case,
        initial=initial,
        epochs=epochs,
        accel_bias=np.asarray(snapshot.accelerometer_turn_on_bias)
        + snapshot.accelerometer_bias,
        gyro_bias=np.asarray(snapshot.gyroscope_turn_on_bias) + snapshot.gyroscope_bias,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class _Score:
    nees: float
    gps: float
    stars: float
    position2: float
    angle2: float
    variance: float
    rejected: int
    false_rejections: int
    elapsed_ms: float
    no_tracker: bool
    peak_condition: float
    before_recovery2: float | None


def _condition(estimate: Estimate[eskf.Nominal]) -> float:
    p = estimate.covariance
    if not np.isfinite(p).all():
        raise FloatingPointError("nonfinite covariance")
    np.linalg.cholesky(p)
    condition = float(np.linalg.cond(p))
    if not np.isfinite(condition):
        raise FloatingPointError("singular covariance")
    return condition


@dataclass(frozen=True, slots=True, kw_only=True)
class ModeDecision:
    """One active mode's gate result and probability change for one sensor."""

    sensor: Literal["gps", "stars"]
    mode: str
    accepted: bool
    nis: float
    prior: float
    posterior: float


@dataclass(frozen=True, slots=True, kw_only=True)
class EpochTrace:
    """Fused errors after an IMU interval and its available corrections."""

    seconds: float
    outage: bool
    position_error_m: float
    attitude_error_rad: float
    covariance_condition: float
    decisions: list[ModeDecision]


def _correct(
    bank: _Bank,
    sensor: GpsPosition | StarTracker,
    case: Scenario,
    decisions: list[ModeDecision] | None,
) -> _Bank:
    if decisions is None:
        return bank.update(sensor, max_nis=case.gate)
    updates: list[Update[_Mode]] = []
    updated = bank.update(sensor, max_nis=case.gate, on_mode=updates.append)
    weights = {m.name: m.probability for m in updated.modes}
    for result in updates:
        mode = result.state
        decisions.append(
            ModeDecision(
                sensor="gps" if isinstance(sensor, GpsPosition) else "stars",
                mode=mode.name,
                accepted=result.accepted,
                nis=result.nis,
                prior=mode.probability,
                posterior=weights[mode.name],
            )
        )
    return updated


def _run(
    replay: _Replay, method: Method, trace: list[EpochTrace] | None = None
) -> _Score:
    case = replay.case
    peak = _condition(replay.initial)
    before = None
    bank = _bank(replay.initial, method)
    transition = (
        np.array([[0.98, 0.02], [0.18, 0.82]]) if method == "imm" else np.eye(1)
    )
    rejected = false_rejections = 0
    no_tracker = True
    gps_nis = star_nis = None
    start = perf_counter_ns()
    for i, epoch in enumerate(replay.epochs, 1):
        bank = bank.predict(transition=transition, control=epoch.control, dt=_DT)
        decisions: list[ModeDecision] | None = [] if trace is not None else None
        for sensor in (epoch.gps, epoch.stars):
            if sensor is None or case.missing(i):
                continue
            spike = (
                case is Scenario.FAULT and i == 15 and isinstance(sensor, GpsPosition)
            )
            if spike and isinstance(sensor, GpsPosition):
                x, y, z = sensor.position
                sensor = replace(sensor, position=(x + 10.0, y, z))
            if i == case.steps:
                # Compare every method at the same point in the sensor schedule.
                prior = bank.estimate()
                if isinstance(sensor, GpsPosition):
                    gps_nis = study.score(
                        np.subtract(sensor.position, prior.point.position),
                        prior.covariance[:3, :3] + sensor.covariance,
                    )
                else:
                    predicted = Rotation.from_quat(
                        hamilton.to_xyzw(prior.point.attitude)
                    )
                    measured = Rotation.from_quat(hamilton.to_xyzw(sensor.attitude))
                    star_nis = study.score(
                        (predicted.inv() * measured).as_rotvec(),
                        prior.covariance[6:9, 6:9] + sensor.covariance,
                    )
            updated = _correct(bank, sensor, case, decisions)
            if updated is bank:
                if spike:
                    rejected += 1
                else:
                    false_rejections += 1
            elif isinstance(sensor, StarTracker):
                no_tracker = False
            bank = updated
        estimate = bank.estimate()
        condition = _condition(estimate)
        peak = max(peak, condition)
        if trace is not None and decisions is not None:
            rotation = Rotation.from_quat(hamilton.to_xyzw(estimate.point.attitude))
            trace.append(
                EpochTrace(
                    seconds=i * _DT,
                    outage=case.missing(i),
                    position_error_m=float(
                        np.linalg.norm(epoch.truth.position - estimate.point.position)
                    ),
                    attitude_error_rad=float(
                        (rotation.inv() * epoch.truth.rotation).magnitude()
                    ),
                    covariance_condition=condition,
                    decisions=decisions,
                )
            )
        if case.missing(i) and not case.missing(i + 1):
            dp = epoch.truth.position - estimate.point.position
            before = float(dp @ dp)
    elapsed = (perf_counter_ns() - start) / 1e6
    assert gps_nis is not None and star_nis is not None
    point = estimate.point
    truth = replay.epochs[-1].truth
    position = truth.position - point.position
    rotation = Rotation.from_quat(hamilton.to_xyzw(point.attitude))
    angle = (rotation.inv() * truth.rotation).as_rotvec()
    error = np.concatenate(
        [
            position,
            truth.velocity - point.velocity,
            angle,
            replay.accel_bias - point.accel_bias,
            replay.gyro_bias - point.gyro_bias,
        ]
    )
    p = estimate.covariance
    return _Score(
        peak_condition=peak,
        no_tracker=no_tracker,
        before_recovery2=before,
        nees=study.score(error, p),
        gps=gps_nis,
        stars=star_nis,
        position2=float(position @ position),
        angle2=float(angle @ angle),
        variance=float(np.trace(p[:3, :3])),
        rejected=rejected,
        false_rejections=false_rejections,
        elapsed_ms=elapsed,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class WorstPosition:
    """Largest terminal position error in the batch and its zero-based trial index."""

    trial: int
    error_m: float


@dataclass(frozen=True, slots=True, kw_only=True)
class Result:
    """One method and scenario, with one terminal score per independent trial."""

    method: Method
    faults: bool
    nees: Consistency
    gps_nis: Consistency
    star_nis: Consistency
    position_rmse_m: float
    position_rms_sigma_m: float
    attitude_rmse_rad: float
    outliers_rejected: int
    valid_rejected: int
    median_replay_ms: float
    scenario: Scenario
    no_tracker_trials: int
    worst_condition: float
    outage_end_rmse_m: float | None
    trace: list[EpochTrace] | None = None
    worst_position: WorstPosition | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class Report:
    """Paired replay configuration and results."""

    seed: int
    trials: int
    python: str
    versions: dict[str, str]
    results: list[Result]
    first_trial: int = 0


def _reproduce(seed: int, index: int, case: Scenario, method: Method) -> str:
    return f"python3.12 -m scripts.ci fusion --seed {seed} --trial {index} --scenario {case.value} --method {method} --table"


def compare(
    *,
    trials: int = 20,
    seed: int = 2027,
    stress: bool = False,
    scenarios: Sequence[Scenario] | None = None,
    methods: Sequence[Method] = _METHODS,
    first_trial: int = 0,
    trace: bool = False,
) -> Report:
    """Compare selected methods on identical trials, optionally tracing one trial.

    first_trial indexes the seed's independent child streams from zero.
    Explicit scenarios replace the default clean and fault pair.
    """
    if type(trials) is not int or trials < 1:
        raise ValueError("trials must be a positive integer")
    if (
        type(first_trial) is not int
        or first_trial < 0
        or type(seed) is not int
        or seed < 0
    ):
        raise ValueError("seed and first_trial must be nonnegative integers")
    if trace and trials != 1:
        raise ValueError("trace requires a single trial")
    if (
        not methods
        or any(m not in _METHODS for m in methods)
        or len(set(methods)) != len(methods)
    ):
        raise ValueError("select distinct supported methods")
    baseline = (Scenario.CLEAN, Scenario.FAULT)
    if scenarios is not None:
        if (
            stress
            or not scenarios
            or len(set(scenarios)) != len(scenarios)
            or any(not isinstance(c, Scenario) for c in scenarios)
        ):
            raise ValueError("select distinct scenarios or use stress")
        cases = list(scenarios)
    else:
        cases = [c for c in Scenario if c not in baseline] if stress else list(baseline)
    results = []
    for case in cases:
        histories = []
        for index in range(first_trial, first_trial + trials):
            try:
                histories.append(
                    _generate(SeedSequence(seed, spawn_key=(index,)), case)
                )
            except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
                exc.add_note(_reproduce(seed, index, case, methods[0]))
                raise
        for method in methods:
            rows = []
            events: list[EpochTrace] | None = [] if trace else None
            for index, history in enumerate(histories, start=first_trial):
                try:
                    rows.append(_run(history, method, events))
                except (ValueError, ArithmeticError, np.linalg.LinAlgError) as exc:
                    exc.add_note(_reproduce(seed, index, case, method))
                    raise
            gaps = [r.before_recovery2 for r in rows if r.before_recovery2 is not None]
            worst = max(range(trials), key=lambda j: rows[j].position2)
            results.append(
                Result(
                    method=method,
                    trace=events,
                    worst_position=WorstPosition(
                        trial=first_trial + worst, error_m=sqrt(rows[worst].position2)
                    ),
                    faults=case is Scenario.FAULT,
                    scenario=case,
                    no_tracker_trials=sum(r.no_tracker for r in rows),
                    worst_condition=max(r.peak_condition for r in rows),
                    outage_end_rmse_m=sqrt(sum(gaps) / trials) if gaps else None,
                    nees=study.summary([r.nees for r in rows], 15),
                    gps_nis=study.summary([r.gps for r in rows], 3),
                    star_nis=study.summary([r.stars for r in rows], 3),
                    position_rmse_m=sqrt(sum(r.position2 for r in rows) / trials),
                    position_rms_sigma_m=sqrt(sum(r.variance for r in rows) / trials),
                    attitude_rmse_rad=sqrt(sum(r.angle2 for r in rows) / trials),
                    outliers_rejected=sum(r.rejected for r in rows),
                    valid_rejected=sum(r.false_rejections for r in rows),
                    median_replay_ms=median(r.elapsed_ms for r in rows),
                )
            )
    return Report(
        seed=seed,
        trials=trials,
        first_trial=first_trial,
        python=python_version(),
        versions={
            name: version(name)
            for name in (
                "numpy",
                "scipy",
                "imu-error-model",
                "quatops",
                "quatops-estimation",
            )
        },
        results=results,
    )


def _table(report: Report) -> None:
    row = report.results[0]
    print(
        f"Trials {report.first_trial}–{report.first_trial + report.trials - 1}, seed {report.seed}, Python {report.python}"
    )
    print(
        f"95% reference ranges   NEES {row.nees.lower:.3f}–{row.nees.upper:.3f}   NIS {row.gps_nis.lower:.3f}–{row.gps_nis.upper:.3f}"
    )
    print(
        "Replay         Method      NEES   GPS NIS  Star NIS   Pos m   RMS σ m  Rad     Spike  Valid   ms     Max cond  Gap m  No star"
    )
    for r in report.results:
        gap = "-" if r.outage_end_rmse_m is None else f"{r.outage_end_rmse_m:.3f}"
        print(
            f"{r.scenario.value:14} {r.method:7} {r.nees.mean:8.3f} {r.gps_nis.mean:8.3f} {r.star_nis.mean:9.3f} {r.position_rmse_m:7.4f} {r.position_rms_sigma_m:8.4f} {r.attitude_rmse_rad:7.5f} {r.outliers_rejected:5} {r.valid_rejected:6} {r.median_replay_ms:6.1f} {r.worst_condition:10.2e} {gap:>6} {r.no_tracker_trials:7}"
        )
    print(
        "Spike and Valid count rejected observations. No star counts trials without an accepted tracker update. Times are median milliseconds per replay."
    )

    if report.trials > 1:
        print("\nReplay largest terminal position errors")
        for r in report.results:
            worst = r.worst_position
            if worst is not None:
                print(
                    f"{worst.error_m:8.3f} m  {_reproduce(report.seed, worst.trial, r.scenario, r.method)}"
                )

    for r in report.results:
        if r.trace is None:
            continue
        print(f"\n{r.scenario.value} / {r.method}   NIS gate {r.scenario.gate}")
        print(
            "Time s    Pos m    Rad     Cond      Sensor / mode / decision / NIS / probability"
        )
        for epoch in r.trace:
            desc = "outage" if epoch.outage else "IMU only"
            if epoch.decisions:
                desc = " | ".join(
                    f"{d.sensor} {d.mode} {'accept' if d.accepted else 'REJECT'} {d.nis:.2f} {d.prior:.3f}->{d.posterior:.3f}"
                    for d in epoch.decisions
                )
            print(
                f"{epoch.seconds:6.1f} {epoch.position_error_m:8.3f} {epoch.attitude_error_rad:7.4f} {epoch.covariance_condition:9.2e}  {desc}"
            )


def _main() -> None:
    parser = ArgumentParser(description=__doc__)
    count = parser.add_mutually_exclusive_group()
    count.add_argument(
        "--trials", type=int, default=20, help="independent trials (default 20)"
    )
    count.add_argument(
        "--trial", type=int, help="replay one zero-based trial with epoch diagnostics"
    )
    parser.add_argument(
        "--method",
        action="append",
        choices=_METHODS,
        help="select a method (repeatable)",
    )
    suite = parser.add_mutually_exclusive_group()
    suite.add_argument(
        "--scenario",
        action="append",
        type=Scenario,
        choices=list(Scenario),
        help="select a scenario (repeatable)",
    )
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument(
        "--table", action="store_true", help="show a compact comparison instead of JSON"
    )
    suite.add_argument(
        "--stress",
        action="store_true",
        help="run the stress cases instead of clean and fault",
    )
    args = parser.parse_args()
    try:
        report = compare(
            trials=1 if args.trial is not None else args.trials,
            seed=args.seed,
            stress=args.stress,
            scenarios=args.scenario,
            methods=args.method or _METHODS,
            first_trial=args.trial or 0,
            trace=args.trial is not None,
        )
    except ValueError as exc:
        parser.error(" ".join([str(exc), *getattr(exc, "__notes__", ())]))
    if args.table:
        _table(report)
    else:
        print(dumps(asdict(report), allow_nan=False, indent=2))


if __name__ == "__main__":
    _main()
