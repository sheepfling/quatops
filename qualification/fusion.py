"""Paired multi-rate IMU, GPS and star-tracker replay with a separate fault scenario."""

from argparse import ArgumentParser
from dataclasses import asdict, dataclass, replace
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
)
from quatops_estimation.measurements import GpsPosition, StarTracker

__all__ = ["Method", "Report", "Result", "compare"]

type Method = Rule | Literal["imm"]
type _Bank = mixture.Bank[eskf.Nominal, _Input, Observation[eskf.Nominal]]
_METHODS: tuple[Method, ...] = ("ekf", "ckf", "ukf", "hybrid", "imm")
_DT = 0.1
_STEPS = 20
_ACCEL = np.array([0.8, -0.3, 0.2])
_GPS = np.diag([0.2, 0.2, 0.4])
_STAR = np.diag([0.005, 0.005, 0.01])
_GATE = 16.27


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
    control: _Input
    gps: GpsPosition | None
    stars: StarTracker | None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class _Replay:
    initial: Estimate[eskf.Nominal]
    epochs: list[_Epoch]
    accel_bias: np.ndarray
    gyro_bias: np.ndarray


def _generate(seed: SeedSequence) -> _Replay:
    imu_seed, initial_seed, gps_seed, star_seed = seed.spawn(4)
    imu = study.navigation_imu(imu_seed)
    gps_rng, star_rng = default_rng(gps_seed), default_rng(star_seed)
    initial = filtering.as_estimate(study.navigation_initial(default_rng(initial_seed)))
    imu.measure(0.0, np.zeros(3), np.eye(3))
    epochs = []
    for i in range(1, _STEPS + 1):
        t = i * _DT
        rotation = Rotation.from_rotvec(t * study.RATE)
        sample = imu.measure(t, t * (_ACCEL + study.UP), rotation.as_matrix())
        control = _Input(
            force=eskf.SpecificForce(
                accel=tuple(sample.acceleration),
                gravity=(0.0, 0.0, -9.81),
                accel_std=study.ACCEL_DENSITY / sqrt(_DT),
            ),
            gyro=tuple(sample.angular_rate),
        )
        gps = None
        stars = None
        if i % 5 == 0:
            position = 0.5 * t * t * _ACCEL + _GPS @ gps_rng.normal(size=3)
            gps = GpsPosition(position=tuple(position), covariance=_GPS @ _GPS.T)
        if i % 2 == 0:
            attitude = rotation * Rotation.from_rotvec(_STAR @ star_rng.normal(size=3))
            stars = StarTracker(
                attitude=hamilton.from_xyzw(attitude.as_quat()),
                covariance=_STAR @ _STAR.T,
            )
        epochs.append(_Epoch(control=control, gps=gps, stars=stars))
    snapshot = imu.snapshot()
    return _Replay(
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


def _run(replay: _Replay, method: Method, faults: bool) -> _Score:
    bank = _bank(replay.initial, method)
    transition = (
        np.array([[0.98, 0.02], [0.18, 0.82]]) if method == "imm" else np.eye(1)
    )
    rejected = false_rejections = 0
    gps_nis = star_nis = None
    start = perf_counter_ns()
    for i, epoch in enumerate(replay.epochs, 1):
        bank = bank.predict(transition=transition, control=epoch.control, dt=_DT)
        for sensor in (epoch.gps, epoch.stars):
            if sensor is None or (faults and 6 <= i <= 12):
                continue
            spike = faults and i == 15 and isinstance(sensor, GpsPosition)
            if spike and isinstance(sensor, GpsPosition):
                x, y, z = sensor.position
                sensor = replace(sensor, position=(x + 10.0, y, z))
            if i == _STEPS:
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
            updated = bank.update(sensor, max_nis=_GATE if faults else None)
            if updated is bank:
                if spike:
                    rejected += 1
                else:
                    false_rejections += 1
            bank = updated
    estimate = bank.estimate()
    elapsed = (perf_counter_ns() - start) / 1e6
    assert gps_nis is not None and star_nis is not None
    point = estimate.point
    t = _STEPS * _DT
    position = 0.5 * t * t * _ACCEL - point.position
    rotation = Rotation.from_quat(hamilton.to_xyzw(point.attitude))
    angle = (rotation.inv() * Rotation.from_rotvec(t * study.RATE)).as_rotvec()
    error = np.concatenate(
        [
            position,
            t * _ACCEL - point.velocity,
            angle,
            replay.accel_bias - point.accel_bias,
            replay.gyro_bias - point.gyro_bias,
        ]
    )
    p = estimate.covariance
    np.linalg.cholesky(p)
    return _Score(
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


@dataclass(frozen=True, slots=True, kw_only=True)
class Report:
    """Paired replay configuration and results."""

    seed: int
    trials: int
    python: str
    versions: dict[str, str]
    results: list[Result]


def compare(*, trials: int = 20, seed: int = 2027) -> Report:
    """Reuse each independently generated sensor history across methods and scenarios."""
    if type(trials) is not int or trials < 1:
        raise ValueError("trials must be a positive integer")
    histories = [_generate(s) for s in SeedSequence(seed).spawn(trials)]
    results = []
    for faults in (False, True):
        for method in _METHODS:
            rows = [_run(h, method, faults) for h in histories]
            results.append(
                Result(
                    method=method,
                    faults=faults,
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
    print(f"{report.trials} paired trials, seed {report.seed}, Python {report.python}")
    print(
        f"95% reference ranges   NEES {row.nees.lower:.3f}–{row.nees.upper:.3f}   NIS {row.gps_nis.lower:.3f}–{row.gps_nis.upper:.3f}"
    )
    print(
        "Replay   Method      NEES   GPS NIS  Star NIS   Pos m   RMS σ m  Rad     Spike  Valid   ms"
    )
    for r in report.results:
        case = "fault" if r.faults else "clean"
        print(
            f"{case:8} {r.method:7} {r.nees.mean:8.3f} {r.gps_nis.mean:8.3f} {r.star_nis.mean:9.3f} {r.position_rmse_m:7.4f} {r.position_rms_sigma_m:8.4f} {r.attitude_rmse_rad:7.5f} {r.outliers_rejected:5} {r.valid_rejected:6} {r.median_replay_ms:6.1f}"
        )
    print(
        "Spike and Valid count rejected observations. Times are median milliseconds per replay."
    )


def _main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=20)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument(
        "--table", action="store_true", help="show a compact comparison instead of JSON"
    )
    args = parser.parse_args()
    try:
        report = compare(trials=args.trials, seed=args.seed)
    except ValueError as exc:
        parser.error(str(exc))
    if args.table:
        _table(report)
    else:
        print(dumps(asdict(report), allow_nan=False, indent=2))


if __name__ == "__main__":
    _main()
