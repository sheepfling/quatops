"""Paired IMU-driven navigation IMM predictions for a complete synthetic flight."""

from argparse import ArgumentParser
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from itertools import batched, groupby
from json import dumps
from math import degrees, hypot, isfinite, sqrt
from pathlib import Path
from typing import get_args

import numpy as np
from scipy.spatial.transform import Rotation

from qualification import _canopy
from qualification import _imu_study as imu
from qualification import friendship as flight
from qualification import friendship_imu as replay
from qualification._flight_trace import Recorder
from qualification._preintegration import Integration, statistics
from qualification.canopy_truth import CanopyProfile
from qualification.friendship import (
    CanopyStress,
    DragModel,
    EntryModels,
    FlightRates,
    Phase,
)
from qualification.friendship_ensemble import _SpecificForce
from qualification.friendship_imu import Aiding, Mission, Sample, Score
from quatops.python import hamilton
from quatops_estimation import eskf
from quatops_estimation.filtering import Algorithm, MotionAlgorithm
from quatops_estimation.forces import Force, ForceEvaluation, TranslationalDynamics
from quatops_estimation.imm import Bank, Mode
from quatops_estimation.inference import Partition
from quatops_estimation.measurements import MeasurementModel

__all__ = ["PhaseScore", "Report", "run"]


@dataclass(frozen=True, slots=True, kw_only=True)
class PhaseScore(Score):
    """Block errors with final and mean position/velocity consistency scores.

    Mean NEES uses elapsed time weights. Mean NIS counts each fix once.
    """

    pv_nis: float | None
    pv_nees: float
    attitude_nees: float
    peak_position_m: float
    peak_velocity_m_s: float
    mean_pv_nees: float
    mean_pv_nis: float | None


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
    adaptive_intervals: bool = False
    canopy_noise: float = flight._AIR_NOISE
    canopy_force_floor: float | None = None
    competing_canopy: bool = False
    adaptive_canopy: bool = False
    coupled_canopy: bool = False
    early_entry: bool = False
    schedule: Aiding = Aiding.STANDARD
    noise_profile: str | None = None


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
            force = _canopy.LOAD if "wind_e" in point.parameters else flight._CAPSULE
            end = force.evaluate(point, 0.0)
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
            load = force.evaluate(mid, -h)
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
        std = [0.01, 2.0, 2.0] if "wind_e" in state.parameters else [0.01]
        influence = step.jacobian[:, 15:] * std
        return replace(step, noise=dt * influence @ influence.T)


def _initial(
    mission: Mission,
    algorithm: MotionAlgorithm,
    root: bool,
    profile_noise: bool = False,
    entry_models: EntryModels = EntryModels.CSAC,
    estimate_inflation: bool = False,
    canopy_noise: float = flight._AIR_NOISE,
    competing_canopy: bool = False,
) -> Bank:
    # Steady drag damps velocity uncertainty. Without process excitation
    # the profile-noise conditioning solve can lose positive definiteness.
    if canopy_noise <= 0:
        raise ValueError("steady canopy noise must be positive")
    nav = replay._initial_state(mission.seed)
    if profile_noise:
        stats = statistics(mission.profile, 1 / mission.hz)
        if not np.any(stats.joint[:3, :3]):
            raise ValueError("profile noise requires nonzero accelerometer uncertainty")
        p = nav.covariance.copy()
        p[9:15, 9:15] = stats.initial_bias
        nav = replace(nav, covariance=p)
    bank = flight._initial(
        drag=DragModel.IMM, entry_models=entry_models, canopy_noise=canopy_noise
    )
    modes: list[Mode] = []
    for mode in bank.modes:
        if competing_canopy and flight._phase(mode) == Phase.CHUTE:
            if mode.name == f"{Phase.CHUTE}/{DragModel.CONSTANT}":
                modes.extend(
                    _canopy.competitors(
                        replace(mode, algorithm=algorithm, square_root=root), nav
                    )
                )
            continue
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
        if competing_canopy:
            enter = _canopy.opening
            load: Force = _canopy.LOAD
        else:
            enter = partial(
                flight._CAPSULE.air.initialize, prior=np.array([[0.0005**2]])
            )
            load = flight._CANOPY
        modes.append(
            Mode(
                name="chute/inflating",
                model=_Inflating(forces=[flight._GRAVITY, load], substeps=4),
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


_ENTRY_HEIGHT = 150_000.0


def _descending_to_entry(state: eskf.Nominal) -> bool:
    """Would the estimated two-body orbit cross the entry gate on descent?"""
    p, v = np.asarray(state.position), np.asarray(state.velocity)
    if p @ v >= 0:
        return False
    radius = np.linalg.norm(p)
    target = flight._R + _ENTRY_HEIGHT
    angular = np.cross(p, v)
    # Energy conservation gives the squared radial velocity at the gate.
    speed2 = v @ v + 2 * flight._MU * (1 / target - 1 / radius)
    return bool(speed2 > (angular @ angular) / target**2)


def _observed(
    bank: Bank, block: _Block, *, early_entry: bool = False
) -> tuple[Phase, ...]:
    """Use a launch prior, estimated altitude and measured non-gravitational load."""
    altitude = np.linalg.norm(block.start.position) - flight._R
    load = np.linalg.norm(block.impulse) / block.dt
    previous = flight._phase(bank.dominant)
    if previous == Phase.ASCENT and (altitude < _ENTRY_HEIGHT or load > 1.0):
        return (Phase.ASCENT,)
    if altitude > _ENTRY_HEIGHT:
        if load > 0.5 or previous == Phase.RETRO:
            return (Phase.COAST, Phase.RETRO)
        if early_entry and _descending_to_entry(block.start):
            return flight._eligible(bank, None)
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


@dataclass(frozen=True, slots=True, kw_only=True)
class _Interval:
    samples: tuple[Sample, ...]
    aid: bool


def _intervals(
    batches: Iterator[tuple[Sample, ...]], *, adaptive: bool
) -> Iterator[_Interval]:
    """Resolve rapid load changes at sensor cadence, retaining aiding epochs."""
    previous = None
    for batch in batches:
        if adaptive:
            loads = [hypot(*s.force) for s in batch]
            if previous is not None:
                loads.insert(0, previous)
            previous = loads[-1]
            if max(loads) - min(loads) > 1.0:
                for sample in batch[:-1]:
                    yield _Interval(samples=(sample,), aid=False)
                batch = batch[-1:]
        yield _Interval(samples=batch, aid=True)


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
    *,
    canopy_force_floor: float | None = None,
    adaptive_canopy: bool = False,
    evidence: _canopy.SwingEvidence | None = None,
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
    switching = (
        _canopy.CanopySwitching(
            available=allowed,
            rates=FlightRates(),
            support_s=evidence.support_s if evidence is not None else 0.0,
        )
        if adaptive_canopy
        else flight._FlightSwitching(available=allowed, rates=FlightRates())
    )
    rate = np.asarray(hamilton.to_rotvec(block.rotation)) / dt
    gyro = rate + block.start.gyro_bias
    if evidence is not None:
        # Buffer this block for subsequent transitions only.
        up = np.asarray(block.start.position) / np.linalg.norm(block.start.position)
        force = hamilton.rotate(block.start.attitude, block.impulse / dt)
        evidence.observe(
            dt=dt,
            lateral=np.cross(up, force),
            rate=np.asarray(hamilton.rotate(block.start.attitude, rate)),
        )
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
        # At terminal descent a large, nearly constant support force
        # balances gravity. Scale averaging uncertainty with the departure
        # from that balance, retaining the instrument covariance above.
        load = float(np.linalg.norm(reading))
        if canopy_force_floor is not None and Phase.CHUTE in allowed:
            allowance = canopy_force_floor + 0.05 * abs(load - hypot(*model.gravity))
        else:
            allowance = 0.03 + 0.05 * load
        covariance += np.eye(3) * allowance**2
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
    adaptive_intervals: bool = False,
    canopy_noise: float = flight._AIR_NOISE,
    canopy_force_floor: float | None = None,
    competing_canopy: bool = False,
    adaptive_canopy: bool = False,
    coupled_canopy: bool = False,
    early_entry: bool = False,
    schedule: Aiding = Aiding.STANDARD,
    noise_profile: str | None = None,
) -> Report:
    """Compare predictions with common EKF corrections.

    Choose scalar, vector or competing entry models. With blind=True the
    bank uses estimated altitude, prior mode and IMU load for eligibility.

    Set competing_canopy to replace the three scalar drag laws with scalar,
    wind and oscillating modes. The latter estimates wind and lateral swing.
    Set adaptive_canopy to adjust competing transitions using the previous
    estimate of vertical braking and lateral state uncertainty. With
    adaptive switching, coupled_canopy also uses prior accelerometer
    and gyro history as evidence for line-induced swing.
    Set estimate_inflation to let uncertain exposed area compete with steady
    drag. The mission inflation duration is used only to generate truth.

    Adaptive intervals use sensor cadence on blocks spanning more than
    1 m/s² in specific force magnitude. Aiding stays on the original grid.
    canopy_noise sets positive steady canopy acceleration noise density in m²/s³.
    Set canopy_force_floor in m/s² to scale averaging uncertainty with
    departure from gravity balance when canopy hypotheses are eligible.

    With blind gates, early_entry admits atmospheric competition when the
    estimated descending orbit crosses 150 km. schedule controls external
    outages. noise_profile fixes the filter calibration independently of
    the simulated sensor when profile_noise is enabled.

    Set trace to write a compressed NumPy archive of block diagnostics on
    completion. An existing file at that path is replaced.
    """
    schedule = Aiding(schedule)
    if noise_profile is not None and not profile_noise:
        raise ValueError("noise profile override requires profile noise")
    calibration = (
        replace(mission, profile=noise_profile)
        if noise_profile is not None
        else mission
    )
    if early_entry and not blind:
        raise ValueError("early entry requires blind sensor gates")
    if coupled_canopy and not adaptive_canopy:
        raise ValueError("coupled canopy requires adaptive canopy switching")
    if adaptive_canopy and not competing_canopy:
        raise ValueError("adaptive canopy requires competing canopy models")
    if canopy_force_floor is not None and (
        not isfinite(canopy_force_floor) or canopy_force_floor <= 0
    ):
        raise ValueError("canopy force floor must be finite and positive")
    entry_models = EntryModels(entry_models)
    bank = _initial(
        calibration,
        algorithm,
        square_root,
        profile_noise=profile_noise,
        entry_models=entry_models,
        estimate_inflation=estimate_inflation,
        canopy_noise=canopy_noise,
        competing_canopy=competing_canopy,
    )
    evidence: _canopy.SwingEvidence | None = None
    recorder = Recorder(bank) if trace else None
    aiding = replay._Aiding(mission, schedule)
    results = []
    ignition = cutoff = drag = deployment = None
    premature = False
    state = bank.estimate()
    batches = _batches(mission, capture_bias=recorder is not None, blind=blind)
    intervals = _intervals(batches, adaptive=adaptive_intervals)
    for phase, history in groupby(
        intervals, key=lambda interval: interval.samples[-1].phase
    ):
        count = fixes = stars = 0
        peak = peak_velocity = integrated_nees = total_nis = 0.0
        nis = None
        duration = angle = accel = position = velocity = 0.0
        for interval in history:
            batch = interval.samples
            count += len(batch)
            block = _Block(
                start=state,
                integration=Integration(profile=calibration.profile)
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
            allowed = (
                _observed(bank, block, early_entry=early_entry)
                if blind
                else _scheduled(bank, sample)
            )
            if coupled_canopy:
                if (
                    bank.dominant.name
                    in ("chute/scalar", "chute/wind", "chute/oscillating")
                    and Phase.CHUTE in allowed
                ):
                    if evidence is None:
                        evidence = _canopy.SwingEvidence()
                else:
                    evidence = None
            bank = _advance(
                bank,
                block,
                allowed,
                model,
                recorder,
                canopy_force_floor=canopy_force_floor,
                adaptive_canopy=adaptive_canopy,
                evidence=evidence,
            )
            air = Phase.ENTRY in allowed
            fix = aiding.fix(sample) if interval.aid else None
            if fix is not None:
                prior = bank.estimate()
                innovation = np.concatenate(
                    [fix.position - prior.position, fix.velocity - prior.velocity]
                )
                innovation_covariance = prior.covariance[:6, :6] + np.diag(
                    np.repeat([3.0**2, 0.15**2], 3)
                )
                nis = imu.score(innovation, innovation_covariance)
                total_nis += nis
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
            star = aiding.star(sample) if interval.aid else None
            if star is not None:
                if recorder:
                    recorder.tracker(bank.estimate(), star, aiding.star_std)
                before_star = bank
                bank = bank.observe_attitude(star, std=aiding.star_std)
                if air:
                    bank = _dissipative(before_star, bank)
                stars += 1
            state = bank.estimate()
            pv_error = np.concatenate(
                [sample.position - state.position, sample.velocity - state.velocity]
            )
            nees = imu.score(pv_error, state.covariance[:6, :6])
            if recorder:
                recorder.record(
                    sample=sample,
                    bank=bank,
                    state=state,
                    start=block.start,
                    rotation=block.rotation,
                    impulse=block.impulse,
                    integration=block.integration,
                    dt=dt,
                    acceleration=truth / dt,
                    reconstructed=reconstructed,
                    pv_error=pv_error,
                    pv_nees=nees,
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
            integrated_nees += dt * nees
            offset = float(np.linalg.norm(pv_error[:3]))
            speed_error = float(np.linalg.norm(pv_error[3:]))
            peak = max(peak, offset)
            peak_velocity = max(peak_velocity, speed_error)
            position += dt * offset**2
            velocity += dt * speed_error**2
        np.linalg.cholesky(state.covariance)
        results.append(
            PhaseScore(
                pv_nis=nis,
                pv_nees=nees,
                peak_velocity_m_s=peak_velocity,
                mean_pv_nees=integrated_nees / duration,
                mean_pv_nis=total_nis / fixes if fixes else None,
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
            adaptive_intervals=adaptive_intervals,
            adaptive_canopy=adaptive_canopy,
            coupled_canopy=coupled_canopy,
            early_entry=early_entry,
            schedule=schedule,
            noise_profile=noise_profile,
            canopy_noise=canopy_noise,
            canopy_force_floor=canopy_force_floor,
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
        adaptive_intervals=adaptive_intervals,
        canopy_noise=canopy_noise,
        canopy_force_floor=canopy_force_floor,
        competing_canopy=competing_canopy,
        adaptive_canopy=adaptive_canopy,
        coupled_canopy=coupled_canopy,
        early_entry=early_entry,
        schedule=schedule,
        noise_profile=noise_profile,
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
    parser.add_argument(
        "--aiding",
        type=Aiding,
        choices=list(Aiding),
        default=Aiding.STANDARD,
        help="Select external aiding during entry",
    )
    parser.add_argument(
        "--noise-profile", help="Override the calibration used by --profile-noise"
    )
    parser.add_argument(
        "--early-entry",
        action="store_true",
        help="Allow entry competition on a descending orbit crossing 150 km (requires --blind)",
    )
    parser.add_argument(
        "--coupled-canopy",
        action="store_true",
        help="Use previous IMU load and angular rate history during adaptive switching",
    )
    parser.add_argument(
        "--adaptive-canopy",
        action="store_true",
        help="Use load and lateral state evidence for canopy transitions",
    )
    parser.add_argument(
        "--adaptive-intervals",
        action="store_true",
        help="Resolve rapid load changes at IMU cadence",
    )
    parser.add_argument(
        "--canopy-noise",
        type=float,
        default=flight._AIR_NOISE,
        help="Steady canopy CWCA spectral density in m²/s³",
    )
    parser.add_argument(
        "--canopy-force-floor",
        type=float,
        help="Scale load uncertainty from gravity balance with this minimum standard deviation in m/s²",
    )
    waveform = parser.add_mutually_exclusive_group()
    waveform.add_argument(
        "--canopy-profile",
        type=Path,
        help="Replay an exact canopy profile from a JSON file, including a stratified draw",
    )
    waveform.add_argument(
        "--canopy-seed",
        type=int,
        help="Draw wind and swing truth independently of the IMU seed",
    )
    parser.add_argument(
        "--canopy-stress",
        type=CanopyStress,
        choices=list(CanopyStress),
        default=defaults.canopy_stress,
        help="Powered descent truth only. Asymmetric and combined require positive --inflation-s.",
    )
    parser.add_argument(
        "--competing-canopy",
        action="store_true",
        help="Compete scalar drag, horizontal wind and oscillatory descent",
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
    parser.add_argument(
        "--star-min-altitude-m",
        type=float,
        default=Mission().star_min_altitude_m,
        help="Minimum altitude for simulated star fixes in meters (default 80000)",
    )
    args = parser.parse_args()
    if args.matrix and args.trace:
        parser.error("--trace needs one prediction configuration per file")
    try:
        profile = None
        if args.canopy_profile is not None:
            profile = CanopyProfile.from_json(args.canopy_profile.read_text())
        elif args.canopy_seed is not None:
            profile = CanopyProfile.draw(args.canopy_seed)
    except (ValueError, TypeError, KeyError, OSError) as exc:
        parser.error(f"invalid canopy profile: {exc}")
    try:
        mission = Mission(
            orbits=args.orbits,
            hz=args.hz,
            profile=args.profile,
            seed=args.seed,
            star_min_altitude_m=args.star_min_altitude_m,
            lifting=args.lifting,
            powered=args.powered,
            inflation_s=args.inflation_s,
            canopy_stress=args.canopy_stress,
            canopy_profile=profile,
        )
    except ValueError as exc:
        parser.error(str(exc))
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
                adaptive_intervals=args.adaptive_intervals,
                canopy_noise=args.canopy_noise,
                competing_canopy=args.competing_canopy or args.coupled_canopy,
                adaptive_canopy=args.adaptive_canopy or args.coupled_canopy,
                coupled_canopy=args.coupled_canopy,
                early_entry=args.early_entry,
                schedule=args.aiding,
                noise_profile=args.noise_profile,
                canopy_force_floor=args.canopy_force_floor,
                estimate_inflation=args.estimate_inflation,
                profile_noise=args.profile_noise,
            )
            print(dumps(asdict(report), allow_nan=False), flush=True)


if __name__ == "__main__":
    _main()
