"""Paired IMU-driven navigation IMM predictions for a complete synthetic flight."""

from argparse import ArgumentParser
from dataclasses import asdict, dataclass, field, replace
from itertools import batched, groupby
from json import dumps
from math import degrees, sqrt
from typing import get_args

import numpy as np
from scipy.spatial.transform import Rotation

from qualification import _imu_study as imu
from qualification import friendship as flight
from qualification import friendship_imu as replay
from qualification.friendship import DragModel, FlightRates, Phase
from qualification.friendship_ensemble import _SpecificForce
from qualification.friendship_imu import Mission, Sample, Score
from quatops.python import hamilton
from quatops_estimation import eskf
from quatops_estimation.filtering import Algorithm, MotionAlgorithm
from quatops_estimation.forces import TranslationalDynamics
from quatops_estimation.imm import Bank
from quatops_estimation.inference import Partition
from quatops_estimation.measurements import MeasurementModel

__all__ = ["PhaseScore", "Report", "run"]


@dataclass(frozen=True, slots=True, kw_only=True)
class PhaseScore(Score):
    """Block RMS plus last-fix innovation and phase-end posterior errors."""

    pv_nis: float | None
    pv_nees: float
    attitude_nees: float
    peak_position_m: float


@dataclass(frozen=True, slots=True, kw_only=True)
class Report:
    """One matched flight with time-weighted errors and transition evidence."""

    mission: Mission
    algorithm: MotionAlgorithm
    square_root: bool
    scores: list[PhaseScore]
    ignition_s: float | None
    cutoff_s: float | None
    drag_s: float | None
    deployment_s: float | None
    premature_canopy: bool


class _Launch(eskf.SpecificForce):
    def prediction_partition(self, state: eskf.Nominal) -> Partition:
        return Partition(
            nonlinear=(6, 7, 8, 9, 10, 11), linear=(0, 1, 2, 3, 4, 5, 12, 13, 14)
        )


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class _AirReading(MeasurementModel):
    reading: np.ndarray

    def residual(self, point: eskf.Nominal) -> np.ndarray:
        result = self.reading - point.accel_bias
        if "drag" in point.parameters:
            load = flight._CAPSULE.evaluate(point, 0.0)
            result -= hamilton.rotate(
                hamilton.conjugate(point.attitude), load.acceleration
            )
        return result

    def jacobian(self, point: eskf.Nominal) -> np.ndarray:
        h = np.eye(3, point.dimension, k=9)
        if "drag" in point.parameters:
            load = flight._CAPSULE.evaluate(point, 0.0)
            to_body = np.asarray(hamilton.to_rotation_matrix(point.attitude)).T
            h += to_body @ load.jacobian
            h[:, 6:9] += hamilton.skew_matrix(to_body @ load.acceleration)
        return h


def _initial(mission: Mission, algorithm: MotionAlgorithm, root: bool) -> Bank:
    nav = replay._initial_state(mission.seed)
    bank = flight._initial(drag=DragModel.IMM)
    modes = []
    for mode in bank.modes:
        model = mode.model
        if isinstance(model, TranslationalDynamics) and mode.state_group == Phase.ENTRY:
            model = replace(model, substeps=1)
        modes.append(
            replace(
                mode,
                state=mode.enter(nav) if mode.enter else nav,
                model=model,
                algorithm=algorithm,
                square_root=root,
            )
        )
    return Bank(modes=tuple(modes))


@dataclass(slots=True, kw_only=True, eq=False)
class _Block:
    """Compose measured body increments relative to the first sample axes."""

    start: eskf.State
    dt: float = 0.0
    rotation: hamilton.Quaternion = (1.0, 0.0, 0.0, 0.0)

    impulse: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def add(self, s: Sample) -> None:
        self.impulse += s.dt * np.asarray(
            hamilton.rotate(self.rotation, s.force - self.start.accel_bias)
        )
        self.rotation = hamilton.boxplus(
            self.rotation, (s.gyro - self.start.gyro_bias) * s.dt, frame="body"
        )
        self.dt += s.dt

    def model(self) -> _Launch:
        mid = np.asarray(self.start.position) + 0.5 * self.dt * np.asarray(
            self.start.velocity
        )
        return _Launch(
            accel=tuple(self.impulse / self.dt + self.start.accel_bias),
            gravity=tuple(replay._gravity(mid)),
            accel_std=imu.ACCEL_DENSITY / sqrt(self.dt),
        )


def _advance(bank: Bank, block: _Block, s: Sample, model: _Launch) -> Bank:
    phase = s.phase
    dt = block.dt
    burn = phase is Phase.RETRO or (phase is Phase.ENTRY and s.phase_seconds <= 5.0)
    allowed: tuple[Phase, ...]
    if phase is Phase.ASCENT:
        allowed = (Phase.ASCENT,)
        bank = replace(
            bank,
            modes=tuple(
                replace(m, model=model) if m.name == Phase.ASCENT else m
                for m in bank.modes
            ),
        )
    elif phase is Phase.COAST:
        allowed = (Phase.COAST,)
    elif burn:
        allowed = (Phase.COAST, Phase.RETRO)
    else:
        allowed = flight._eligible(bank, None)
    switching = flight._FlightSwitching(available=allowed, rates=FlightRates())
    gyro = np.asarray(hamilton.to_rotvec(block.rotation)) / dt + block.start.gyro_bias
    bank = replace(bank, switching=switching).predict(
        dt=dt,
        gyro=gyro,
        gyro_std=imu.GYRO_DENSITY / sqrt(dt),
        gyro_walk_std=imu.BIAS_WALK,
        accel_walk_std=imu.ACCEL_WALK,
    )
    if phase is Phase.ASCENT:
        return bank
    reading = np.asarray(
        hamilton.rotate(hamilton.conjugate(block.rotation), block.impulse / dt)
    )
    reading += block.start.accel_bias
    variance = model.accel_std**2
    if phase is Phase.COAST:
        return bank.update(
            _AirReading(reading=reading, covariance=np.eye(3) * variance)
        )
    if burn:
        return bank.update(
            _SpecificForce(reading=reading, dt=dt, covariance=np.eye(3) * variance)
        )
    # Allow for comparing an interval mean to the endpoint air load.
    variance += (0.03 + 0.05 * np.linalg.norm(reading)) ** 2
    return bank.update(_AirReading(reading=reading, covariance=np.eye(3) * variance))


def run(
    mission: Mission,
    *,
    algorithm: MotionAlgorithm = "ekf",
    square_root: bool = False,
) -> Report:
    """Compare prediction rules with common EKF corrections and scheduled phase eligibility."""
    bank = _initial(mission, algorithm, square_root)
    aiding = replay._Aiding(mission.seed)
    results = []
    ignition = cutoff = drag = deployment = None
    premature = False
    state = bank.estimate()
    for phase, history in groupby(replay.samples(mission), key=lambda s: s.phase):
        count = fixes = stars = 0
        peak = 0.0
        nis = None
        duration = angle = accel = position = velocity = 0.0
        stride = max(1, mission.hz // 2) if phase is Phase.CHUTE else mission.hz
        for batch in batched(history, stride):
            count += len(batch)
            block = _Block(start=state)
            truth = np.zeros(3)
            for sample in batch:
                block.add(sample)
                truth += sample.dt * sample.acceleration
            sample = batch[-1]
            dt = block.dt
            duration += dt
            model = block.model()
            delta = model.acceleration(state) - truth / dt
            accel += dt * float(delta @ delta)
            bank = _advance(bank, block, sample, model)
            fix = aiding.fix(sample)
            if fix is not None:
                prior = bank.estimate()
                innovation = np.concatenate(
                    [fix.position - prior.position, fix.velocity - prior.velocity]
                )
                nis = imu.score(
                    innovation,
                    prior.covariance[:6, :6] + np.diag(np.repeat([3.0**2, 0.15**2], 3)),
                )
                bank = bank.observe_position(fix.position, std=3.0).observe_velocity(
                    fix.velocity, std=0.15
                )
                fixes += 1
            star = aiding.star(sample)
            if star is not None:
                bank = bank.observe_attitude(star, std=0.005)
                stars += 1
            state = bank.estimate()
            weights = dict.fromkeys(Phase, 0.0)
            for mode in bank.modes:
                weights[flight._phase(mode)] += mode.probability
            t = sample.phase_seconds
            if (
                phase is Phase.RETRO
                and ignition is None
                and weights[Phase.RETRO] >= 0.9
            ):
                ignition = t
            if phase is Phase.ENTRY:
                if t <= 5 and cutoff is None and weights[Phase.COAST] >= 0.9:
                    cutoff = t
                if (
                    t > 5
                    and drag is None
                    and weights[Phase.ENTRY] >= 0.9
                    and isinstance(bank.switching, flight._FlightSwitching)
                    and Phase.COAST in bank.switching.available
                ):
                    drag = t - 5
                premature |= weights[Phase.CHUTE] >= 0.9
            if (
                phase is Phase.CHUTE
                and deployment is None
                and weights[Phase.CHUTE] >= 0.9
            ):
                deployment = t
            estimate = Rotation.from_quat(hamilton.to_xyzw(state.attitude))
            angle += dt * float((estimate.inv() * sample.attitude).magnitude() ** 2)
            offset = float(np.linalg.norm(sample.position - state.position))
            peak = max(peak, offset)
            position += dt * offset**2
            velocity += dt * float(np.sum((sample.velocity - state.velocity) ** 2))
        np.linalg.cholesky(state.covariance)
        results.append(
            PhaseScore(
                pv_nis=nis,
                pv_nees=imu.score(
                    np.concatenate(
                        [
                            sample.position - state.position,
                            sample.velocity - state.velocity,
                        ]
                    ),
                    state.covariance[:6, :6],
                ),
                attitude_nees=imu.score(
                    (estimate.inv() * sample.attitude).as_rotvec(),
                    state.covariance[6:9, 6:9],
                ),
                peak_position_m=peak,
                phase=phase,
                samples=count,
                end_s=sample.seconds,
                altitude_m=float(np.linalg.norm(sample.position) - flight._R),
                fixes=fixes,
                stars=stars,
                attitude_deg=degrees(sqrt(angle / duration)),
                acceleration_m_s2=sqrt(accel / duration),
                position_m=sqrt(position / duration),
                velocity_m_s=sqrt(velocity / duration),
            )
        )
    return Report(
        mission=mission,
        algorithm=algorithm,
        square_root=square_root,
        scores=results,
        ignition_s=ignition,
        cutoff_s=cutoff,
        drag_s=drag,
        deployment_s=deployment,
        premature_canopy=premature,
    )


def _main() -> None:
    parser = ArgumentParser(description=__doc__)
    defaults = Mission()
    parser.add_argument(
        "--orbits", type=int, choices=flight.ORBIT_COUNTS, default=defaults.orbits
    )
    parser.add_argument("--hz", type=int, default=defaults.hz)
    parser.add_argument("--profile", default=defaults.profile)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    algorithms: tuple[MotionAlgorithm, ...] = (*get_args(Algorithm.__value__), "hybrid")
    parser.add_argument("--algorithm", choices=algorithms)
    parser.add_argument(
        "--matrix",
        action="store_true",
        help="Run every prediction rule in both covariance forms",
    )
    parser.add_argument("--square-root", action="store_true")
    args = parser.parse_args()
    mission = Mission(
        orbits=args.orbits, hz=args.hz, profile=args.profile, seed=args.seed
    )
    if args.matrix and (args.algorithm or args.square_root):
        parser.error("--matrix already covers all algorithms and both forms")
    selected: tuple[MotionAlgorithm, ...] = (
        algorithms if args.matrix else (args.algorithm or "ekf",)
    )
    for rule in selected:
        for root in (False, True) if args.matrix else (args.square_root,):
            report = run(mission, algorithm=rule, square_root=root)
            print(dumps(asdict(report), allow_nan=False), flush=True)


if __name__ == "__main__":
    _main()
