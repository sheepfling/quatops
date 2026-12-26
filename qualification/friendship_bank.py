"""Paired IMU-driven navigation IMM predictions for a complete synthetic flight."""

from argparse import ArgumentParser
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from itertools import batched, groupby
from json import dumps
from math import degrees, hypot, sqrt
from pathlib import Path
from typing import get_args

import numpy as np
from scipy.spatial.transform import Rotation

from qualification import _imu_study as imu
from qualification import friendship as flight
from qualification import friendship_imu as replay
from qualification._flight_trace import Recorder
from qualification._preintegration import Integration, statistics
from qualification.friendship import DragModel, EntryModels, FlightRates, Phase
from qualification.friendship_ensemble import _SpecificForce
from qualification.friendship_imu import Mission, Sample, Score
from quatops.python import hamilton
from quatops_estimation import eskf
from quatops_estimation.filtering import Algorithm, MotionAlgorithm
from quatops_estimation.forces import ForceEvaluation, TranslationalDynamics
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
    entry_models: EntryModels
    blind: bool
    scores: list[PhaseScore]
    ignition_s: float | None
    cutoff_s: float | None
    drag_s: float | None
    deployment_s: float | None
    premature_canopy: bool
    estimate_inflation: bool = False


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

    midpoint_s: float = 0.0

    def _load(self, point: eskf.Nominal) -> ForceEvaluation | None:
        if "vtc_v" in point.parameters:
            return flight._VECTOR.evaluate(point, 0.0)
        if "drag" in point.parameters:
            end = flight._CAPSULE.evaluate(point, 0.0)
            h = self.midpoint_s
            if not h:
                return end
            # Back up half a block using the predicted net acceleration.
            # Differentiate through the velocity change as drag rises.
            gravity = flight._GRAVITY.evaluate(point, 0.0)
            mid = replace(
                point,
                position=tuple(
                    np.asarray(point.position) - h * np.asarray(point.velocity)
                ),
                velocity=tuple(
                    np.asarray(point.velocity)
                    - h * (end.acceleration + gravity.acceleration)
                ),
            )
            load = flight._CAPSULE.evaluate(mid, 0.0)
            jacobian = load.jacobian.copy()
            jacobian[:, 3:6] -= h * load.jacobian[:, :3]
            jacobian -= h * load.jacobian[:, 3:6] @ (end.jacobian + gravity.jacobian)
            return ForceEvaluation(acceleration=load.acceleration, jacobian=jacobian)
        return None

    def residual(self, point: eskf.Nominal) -> np.ndarray:
        result = self.reading - point.accel_bias
        load = self._load(point)
        if load is not None:
            result -= hamilton.rotate(
                hamilton.conjugate(point.attitude), load.acceleration
            )
        return result

    def jacobian(self, point: eskf.Nominal) -> np.ndarray:
        h = np.eye(3, point.dimension, k=9)
        load = self._load(point)
        if load is not None:
            to_body = np.asarray(hamilton.to_rotation_matrix(point.attitude)).T
            h += to_body @ load.jacobian
            h[:, 6:9] += hamilton.skew_matrix(to_body @ load.acceleration)
        return h


class _Inflating(TranslationalDynamics):
    """Estimate effective canopy drag over each IMU interval.

    A random change in exposed area acts throughout the interval. Propagate
    its uncertainty through the same sensitivity as the drag parameter so
    the force observation can correct the accompanying velocity change.
    """

    def __call__(self, state: eskf.Nominal, dt: float) -> eskf.TranslationStep:
        step = super().__call__(state, dt)
        sensitivity = step.jacobian[:, -1]
        variance = 0.01**2 * dt
        return replace(step, noise=variance * np.outer(sensitivity, sensitivity))


def _initial(
    mission: Mission,
    algorithm: MotionAlgorithm,
    root: bool,
    profile_noise: bool = False,
    entry_models: EntryModels = EntryModels.CSAC,
    estimate_inflation: bool = False,
) -> Bank:
    nav = replay._initial_state(mission.seed)
    if profile_noise:
        stats = statistics(mission.profile, 1 / mission.hz)
        if not np.any(stats.joint[:3, :3]):
            raise ValueError("profile noise requires nonzero accelerometer uncertainty")
        p = nav.covariance.copy()
        p[9:15, 9:15] = stats.initial_bias
        nav = replace(nav, covariance=p)
    bank = flight._initial(drag=DragModel.IMM, entry_models=entry_models)
    modes = []
    for mode in bank.modes:
        model = mode.model
        if (
            isinstance(model, TranslationalDynamics)
            and flight._phase(mode) == Phase.ENTRY
        ):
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
    if estimate_inflation:
        # Separate group so fully open modes cannot mix their drag into a
        # newly opening canopy. Carry navigation across the transition.
        enter = partial(flight._CAPSULE.air.initialize, prior=np.array([[0.0005**2]]))
        modes.append(
            Mode(
                name="chute/inflating",
                model=_Inflating(forces=[flight._GRAVITY, flight._CANOPY], substeps=4),
                state=enter(nav),
                enter=enter,
                probability=0.0,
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


def _scheduled(bank: Bank, s: Sample) -> tuple[Phase, ...]:
    if s.phase == Phase.ASCENT:
        return (Phase.ASCENT,)
    if s.phase == Phase.COAST:
        return (Phase.COAST,)
    if s.phase == Phase.RETRO or (s.phase == Phase.ENTRY and s.phase_seconds <= 5):
        return (Phase.COAST, Phase.RETRO)
    return flight._eligible(bank, None)


def _observed(bank: Bank, block: _Block) -> tuple[Phase, ...]:
    """Use a launch prior, estimated altitude and measured non-gravitational load."""
    altitude = np.linalg.norm(block.start.position) - flight._R
    load = np.linalg.norm(block.impulse) / block.dt
    previous = flight._phase(bank.dominant)
    if previous == Phase.ASCENT and (altitude < 150000 or load > 1.0):
        return (Phase.ASCENT,)
    if altitude > 150000:
        if load > 0.5 or previous == Phase.RETRO:
            return (Phase.COAST, Phase.RETRO)
        return (Phase.COAST,)
    return flight._eligible(bank, None)


def _split_burn_edges(batch: tuple[Sample, ...]) -> Iterator[tuple[Sample, ...]]:
    """Keep partial burns from corrupting the held-thrust and bias estimates."""
    start = 0
    last = hypot(*batch[0].force)
    for i in range(1, len(batch)):
        load = hypot(*batch[i].force)
        if min(load, last) < 0.5 and abs(load - last) > 1.0:
            yield batch[start:i]
            start = i
        last = load
    yield batch[start:]


def _batches(
    mission: Mission, *, capture_bias: bool, blind: bool
) -> Iterator[tuple[Sample, ...]]:
    stream = replay.samples(mission, capture_bias=capture_bias)
    if blind:
        for batch in batched(stream, max(1, mission.hz // 2)):
            yield from _split_burn_edges(batch)
        return
    for phase, history in groupby(stream, key=lambda s: s.phase):
        stride = max(1, mission.hz // 2) if phase == Phase.CHUTE else mission.hz
        yield from batched(history, stride)


def _dissipative(prior: Bank, posterior: Bank) -> Bank:
    """Reject updates implying propulsion by passive drag before the next prediction."""

    def valid(mode: Mode) -> bool:
        p = mode.state.parameters
        return p.get("drag", 0.0) >= 0 and p.get("vtc_v", 0.0) <= 0

    if all(not m.probability or valid(m) for m in posterior.modes):
        return posterior
    mass = sum(m.probability for m in posterior.modes if valid(m))
    if not mass:
        return prior
    return replace(
        posterior,
        modes=tuple(
            replace(m, probability=m.probability / mass if valid(m) else 0.0)
            for m in posterior.modes
        ),
    )


def _advance(
    bank: Bank,
    block: _Block,
    allowed: tuple[Phase, ...],
    model: _Launch,
    recorder: Recorder | None = None,
) -> Bank:
    dt = block.dt
    burn = Phase.RETRO in allowed
    if Phase.ASCENT in allowed:
        bank = replace(
            bank,
            modes=tuple(
                replace(m, model=model) if m.name == Phase.ASCENT else m
                for m in bank.modes
            ),
        )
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
        axes = slice(0 if Phase.ASCENT in allowed else 6, 15)

        def inject(mode: Mode) -> Mode:
            if not mode.probability:
                return mode
            p = mode.state.covariance.copy()
            p[axes, axes] += q[axes, axes]
            return replace(mode, state=replace(mode.state, covariance=p))

        bank = replace(bank, modes=tuple(map(inject, bank.modes)))
    if recorder:
        recorder.predict(bank)
    if Phase.ASCENT in allowed:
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
    if Phase.ENTRY in allowed:
        # Allow for comparing an interval mean to the endpoint air load.
        covariance += np.eye(3) * (0.03 + 0.05 * np.linalg.norm(reading)) ** 2
    source = (
        _SpecificForce(reading=reading, dt=dt, covariance=covariance)
        if burn
        else _AirReading(
            reading=reading,
            covariance=covariance,
            midpoint_s=dt / 2
            if Phase.CHUTE in allowed
            and any(isinstance(m.model, _Inflating) for m in bank.modes)
            else 0.0,
        )
    )
    if integration is None:
        return _dissipative(
            bank,
            bank.update(source, on_mode=recorder.force.append if recorder else None),
        )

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

    return _dissipative(
        bank,
        bank.update(condition, on_mode=recorder.force.append if recorder else None),
    )


def run(
    mission: Mission,
    *,
    algorithm: MotionAlgorithm = "ekf",
    square_root: bool = False,
    profile_noise: bool = False,
    trace: Path | None = None,
    entry_models: EntryModels = EntryModels.CSAC,
    estimate_inflation: bool = False,
    blind: bool = False,
) -> Report:
    """Compare predictions with common EKF corrections.

    Choose scalar, vector or competing entry models. With blind=True the
    bank uses estimated altitude, prior mode and IMU load for eligibility.

    Set estimate_inflation to let uncertain exposed area compete with steady
    drag. The mission inflation duration is used only to generate truth.

    Set trace to write a compressed NumPy archive of block diagnostics on
    completion. An existing file at that path is replaced.
    """
    entry_models = EntryModels(entry_models)
    bank = _initial(
        mission, algorithm, square_root, profile_noise, entry_models, estimate_inflation
    )
    recorder = Recorder(bank) if trace else None
    aiding = replay._Aiding(mission.seed)
    results = []
    ignition = cutoff = drag = deployment = None
    premature = False
    state = bank.estimate()
    batches = _batches(mission, capture_bias=recorder is not None, blind=blind)
    for phase, history in groupby(batches, key=lambda batch: batch[-1].phase):
        count = fixes = stars = 0
        peak = 0.0
        nis = None
        duration = angle = accel = position = velocity = 0.0
        for batch in history:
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
            allowed = _observed(bank, block) if blind else _scheduled(bank, sample)
            bank = _advance(bank, block, allowed, model, recorder)
            air = Phase.ENTRY in allowed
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
                before_fix = bank
                bank = bank.observe_position(fix.position, std=3.0).observe_velocity(
                    fix.velocity, std=0.15
                )
                if air:
                    bank = _dissipative(before_fix, bank)
                fixes += 1
            star = aiding.star(sample)
            if star is not None:
                if recorder:
                    recorder.tracker(bank.estimate(), star, 0.005)
                before_star = bank
                bank = bank.observe_attitude(star, std=0.005)
                if air:
                    bank = _dissipative(before_star, bank)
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
                    t > (0 if blind else 5)
                    and drag is None
                    and weights[Phase.ENTRY] >= 0.9
                    and isinstance(bank.switching, flight._FlightSwitching)
                    and Phase.COAST in bank.switching.available
                ):
                    drag = t if blind else t - 5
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
            entry_models=entry_models,
            blind=blind,
        )
    return Report(
        entry_models=entry_models,
        blind=blind,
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
        estimate_inflation=estimate_inflation,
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
    parser.add_argument(
        "--estimate-inflation",
        action="store_true",
        help="Compete an opening canopy against steady drag models",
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
    parser.add_argument(
        "--entry-models",
        choices=list(EntryModels),
        type=EntryModels,
        default=EntryModels.CSAC,
    )
    parser.add_argument(
        "--lifting", action="store_true", help="Banked lifting entry truth"
    )
    parser.add_argument(
        "--inflation-s",
        type=float,
        default=0.0,
        help="Canopy inflation duration in seconds",
    )
    parser.add_argument(
        "--blind",
        action="store_true",
        help="Select eligibility from estimated altitude and measured load without phase labels",
    )
    parser.add_argument(
        "--powered",
        action="store_true",
        help="Integrate two-stage ascent, elliptical orbit and rigid-body attitude",
    )
    args = parser.parse_args()
    if args.matrix and args.trace:
        parser.error("--trace needs one prediction configuration per file")
    mission = Mission(
        orbits=args.orbits,
        hz=args.hz,
        profile=args.profile,
        seed=args.seed,
        lifting=args.lifting,
        powered=args.powered,
        inflation_s=args.inflation_s,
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
                entry_models=args.entry_models,
                blind=args.blind,
                estimate_inflation=args.estimate_inflation,
                profile_noise=args.profile_noise,
            )
            print(dumps(asdict(report), allow_nan=False), flush=True)


if __name__ == "__main__":
    _main()
