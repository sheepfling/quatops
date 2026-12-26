"""Paired IMU-driven navigation IMM predictions for a complete synthetic flight."""

from argparse import ArgumentParser
from dataclasses import asdict, dataclass, field, replace
from itertools import batched, groupby
from json import dumps
from math import degrees, sqrt
from pathlib import Path
from typing import get_args

import numpy as np
from scipy.spatial.transform import Rotation

from qualification import _imu_study as imu
from qualification import friendship as flight
from qualification import friendship_imu as replay
from qualification._flight_trace import Recorder
from qualification._preintegration import Integration, statistics
from qualification.friendship import DragModel, FlightRates, Phase
from qualification.friendship_ensemble import _SpecificForce
from qualification.friendship_imu import Mission, Sample, Score
from quatops.python import hamilton
from quatops_estimation import eskf
from quatops_estimation.filtering import Algorithm, MotionAlgorithm
from quatops_estimation.forces import TranslationalDynamics
from quatops_estimation.imm import Bank, Mode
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
    profile_noise: bool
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
class _IntegratedLaunch(_Launch):
    increments: np.ndarray
    sensitivity: np.ndarray
    bias: np.ndarray

    def prediction_partition(self, state: eskf.Nominal) -> Partition:
        return Partition(nonlinear=tuple(range(6, 15)), linear=tuple(range(6)))

    def __call__(self, state: eskf.Nominal, dt: float) -> eskf.TranslationStep:
        delta = np.concatenate([state.accel_bias, state.gyro_bias]) - self.bias
        dp, dv = (self.increments + self.sensitivity @ delta).reshape(2, 3)
        r = np.asarray(hamilton.to_rotation_matrix(state.attitude))
        gravity = np.asarray(self.gravity)
        j = np.eye(6, 15)
        j[:3, 3:6] = np.eye(3) * dt
        for start, increment in ((0, dp), (3, dv)):
            rows = slice(start, start + 3)
            j[rows, 6:9] = -r @ hamilton.skew_matrix(increment)
            j[rows, 9:] = r @ self.sensitivity[rows]
        return eskf.TranslationStep(
            position=tuple(
                state.position
                + dt * np.asarray(state.velocity)
                + r @ dp
                + 0.5 * dt**2 * gravity
            ),
            velocity=tuple(state.velocity + r @ dv + dt * gravity),
            jacobian=j,
        )


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class _ConditionalReading(MeasurementModel):
    """Condition shared measurement noise on the predicted state error."""

    source: MeasurementModel
    center: eskf.State
    gain: np.ndarray

    def residual(self, point: eskf.Nominal) -> np.ndarray:
        ref = self.center.attitude
        return self.source.residual(point) - self.gain @ (
            point.coordinates(ref) - self.center.coordinates(ref)
        )

    def jacobian(self, point: eskf.Nominal) -> np.ndarray | None:
        h = self.source.jacobian(point)
        return None if h is None else h + self.gain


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


def _initial(
    mission: Mission,
    algorithm: MotionAlgorithm,
    root: bool,
    profile_noise: bool = False,
) -> Bank:
    nav = replay._initial_state(mission.seed)
    if profile_noise:
        stats = statistics(mission.profile, 1 / mission.hz)
        if not np.any(stats.joint[:3, :3]):
            raise ValueError("profile noise requires nonzero accelerometer uncertainty")
        p = nav.covariance.copy()
        p[9:15, 9:15] = stats.initial_bias
        nav = replace(nav, covariance=p)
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
    integration: Integration | None = None
    dt: float = 0.0
    rotation: hamilton.Quaternion = (1.0, 0.0, 0.0, 0.0)

    impulse: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def add(self, s: Sample) -> None:
        if self.integration is not None:
            self.integration.add(
                rotation=self.rotation,
                impulse=self.impulse,
                force=s.force - self.start.accel_bias,
                angle=(s.gyro - self.start.gyro_bias) * s.dt,
                dt=s.dt,
            )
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
        if self.integration is not None:
            return _IntegratedLaunch(
                accel=tuple(self.impulse / self.dt + self.start.accel_bias),
                gravity=tuple(replay._gravity(mid)),
                accel_std=0.0,
                increments=np.concatenate(
                    [self.integration.displacement, self.impulse]
                ),
                sensitivity=self.integration.transition[:6, 9:15],
                bias=np.concatenate([self.start.accel_bias, self.start.gyro_bias]),
            )
        return _Launch(
            accel=tuple(self.impulse / self.dt + self.start.accel_bias),
            gravity=tuple(replay._gravity(mid)),
            accel_std=imu.ACCEL_DENSITY / sqrt(self.dt),
        )


def _advance(
    bank: Bank,
    block: _Block,
    s: Sample,
    model: _Launch,
    recorder: Recorder | None = None,
) -> Bank:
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
    integration = block.integration
    bank = replace(bank, switching=switching).predict(
        dt=dt,
        gyro=gyro,
        gyro_std=0.0 if integration else imu.GYRO_DENSITY / sqrt(dt),
        gyro_walk_std=0.0 if integration else imu.BIAS_WALK,
        accel_walk_std=0.0 if integration else imu.ACCEL_WALK,
    )
    if integration is not None:
        q = integration.world_noise(block.start.attitude)
        axes = slice(0 if phase is Phase.ASCENT else 6, 15)

        def inject(mode: Mode) -> Mode:
            if not mode.probability:
                return mode
            p = mode.state.covariance.copy()
            p[axes, axes] += q[axes, axes]
            return replace(mode, state=replace(mode.state, covariance=p))

        bank = replace(bank, modes=tuple(map(inject, bank.modes)))
    if recorder:
        recorder.predict(bank)
    if phase is Phase.ASCENT:
        return bank
    reading = np.asarray(
        hamilton.rotate(hamilton.conjugate(block.rotation), block.impulse / dt)
    )
    reading += block.start.accel_bias
    covariance = np.eye(3) * model.accel_std**2
    if integration is not None:
        h = integration.observation(block.rotation, block.impulse, dt)
        shared = integration.covariance @ h.T
        covariance = h @ shared
    if not burn and phase is not Phase.COAST:
        # Allow for comparing an interval mean to the endpoint air load.
        covariance += np.eye(3) * (0.03 + 0.05 * np.linalg.norm(reading)) ** 2
    source = (
        _SpecificForce(reading=reading, dt=dt, covariance=covariance)
        if burn
        else _AirReading(reading=reading, covariance=covariance)
    )
    if integration is None:
        return bank.update(source, on_mode=recorder.force.append if recorder else None)

    def condition(mode: Mode) -> MeasurementModel:
        state = mode.state
        cross = np.zeros((state.dimension, 3))
        cross[6:15] = shared[6:15]
        factor = np.linalg.cholesky(state.covariance)
        whitened = np.linalg.solve(factor, cross)
        gain = np.linalg.solve(factor.T, whitened).T
        return _ConditionalReading(
            center=state,
            source=source,
            gain=gain,
            covariance=source.covariance - whitened.T @ whitened,
        )

    return bank.update(condition, on_mode=recorder.force.append if recorder else None)


def run(
    mission: Mission,
    *,
    algorithm: MotionAlgorithm = "ekf",
    square_root: bool = False,
    profile_noise: bool = False,
    trace: Path | None = None,
) -> Report:
    """Compare predictions with common EKF corrections and scheduled eligibility.

    Set trace to write a compressed NumPy archive of block diagnostics on
    completion. An existing file at that path is replaced.
    """
    bank = _initial(mission, algorithm, square_root, profile_noise)
    recorder = Recorder(bank) if trace else None
    aiding = replay._Aiding(mission.seed)
    results = []
    ignition = cutoff = drag = deployment = None
    premature = False
    state = bank.estimate()
    for phase, history in groupby(
        replay.samples(mission, capture_bias=recorder is not None),
        key=lambda s: s.phase,
    ):
        count = fixes = stars = 0
        peak = 0.0
        nis = None
        duration = angle = accel = position = velocity = 0.0
        stride = max(1, mission.hz // 2) if phase is Phase.CHUTE else mission.hz
        for batch in batched(history, stride):
            count += len(batch)
            block = _Block(
                start=state,
                integration=Integration(profile=mission.profile)
                if profile_noise
                else None,
            )
            truth = np.zeros(3)
            for sample in batch:
                block.add(sample)
                truth += sample.dt * sample.acceleration
            sample = batch[-1]
            dt = block.dt
            duration += dt
            model = block.model()
            reconstructed = np.asarray(model.acceleration(state))
            delta = reconstructed - truth / dt
            accel += dt * float(delta @ delta)
            bank = _advance(bank, block, sample, model, recorder)
            fix = aiding.fix(sample)
            if fix is not None:
                prior = bank.estimate()
                innovation = np.concatenate(
                    [fix.position - prior.position, fix.velocity - prior.velocity]
                )
                innovation_covariance = prior.covariance[:6, :6] + np.diag(
                    np.repeat([3.0**2, 0.15**2], 3)
                )
                nis = imu.score(innovation, innovation_covariance)
                if recorder:
                    recorder.pv = np.linalg.solve(
                        np.linalg.cholesky(innovation_covariance), innovation
                    )
                bank = bank.observe_position(fix.position, std=3.0).observe_velocity(
                    fix.velocity, std=0.15
                )
                fixes += 1
            star = aiding.star(sample)
            if star is not None:
                if recorder:
                    recorder.tracker(bank.estimate(), star, 0.005)
                bank = bank.observe_attitude(star, std=0.005)
                stars += 1
            state = bank.estimate()
            if recorder:
                recorder.record(
                    sample=sample,
                    bank=bank,
                    state=state,
                    start=block.start,
                    dt=dt,
                    acceleration=truth / dt,
                    reconstructed=reconstructed,
                )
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
    if recorder and trace:
        recorder.save(
            trace,
            mission,
            algorithm=algorithm,
            square_root=square_root,
            profile_noise=profile_noise,
        )
    return Report(
        mission=mission,
        algorithm=algorithm,
        square_root=square_root,
        scores=results,
        profile_noise=profile_noise,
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
    parser.add_argument(
        "--profile-noise",
        action="store_true",
        help="Preintegrate the selected instrument covariance",
    )
    parser.add_argument(
        "--trace", type=Path, help="Save block diagnostics to a NumPy archive"
    )
    args = parser.parse_args()
    if args.matrix and args.trace:
        parser.error("--trace needs one prediction configuration per file")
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
            report = run(
                mission,
                algorithm=rule,
                square_root=root,
                trace=args.trace,
                profile_noise=args.profile_noise,
            )
            print(dumps(asdict(report), allow_nan=False), flush=True)


if __name__ == "__main__":
    _main()
