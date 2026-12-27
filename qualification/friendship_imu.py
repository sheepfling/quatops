"""Stream six-axis IMU data and reconstruct a synthetic orbital flight."""

from argparse import ArgumentParser
from collections.abc import Iterator
from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from itertools import groupby
from json import dumps
from math import ceil, degrees, isfinite, pi, sin, sqrt

import numpy as np
from imu_error_model import ImuModel, load_example_profile
from numpy.random import SeedSequence, default_rng
from scipy.interpolate import CubicHermiteSpline
from scipy.spatial.transform import Rotation

from qualification import _imu_study as imu
from qualification import friendship as flight
from qualification._flight_dynamics import Truth, powered
from qualification.canopy_truth import CanopyProfile
from qualification.friendship import CanopyStress, Conditions, Phase
from quatops.python import hamilton
from quatops_estimation import eskf

__all__ = ["Aiding", "Mission", "Sample", "Score", "run", "samples"]


@dataclass(frozen=True, slots=True, kw_only=True)
class Mission:
    """Sampling, instrument and replay settings for one continuous flight."""

    orbits: int = 1
    hz: int = 10
    profile: str = "hg1700ag58"
    seed: int = 41
    lifting: bool = False
    inflation_s: float = 0.0
    powered: bool = False
    canopy_stress: CanopyStress = CanopyStress.NONE
    canopy_profile: CanopyProfile | None = None
    star_min_altitude_m: float = 80000.0

    def __post_init__(self) -> None:
        if not isfinite(self.star_min_altitude_m) or self.star_min_altitude_m < 0:
            raise ValueError("star minimum altitude must be finite and nonnegative")
        stress = CanopyStress(self.canopy_stress)
        if (
            stress != CanopyStress.NONE or self.canopy_profile is not None
        ) and not self.powered:
            raise ValueError("canopy stress requires powered flight")
        stress.check_duration(self.inflation_s)
        if self.orbits not in flight.ORBIT_COUNTS:
            raise ValueError("expected one to three orbits")
        if self.hz < 2:
            raise ValueError("expected at least 2 Hz")


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Sample:
    """Interval-mean body readings and independent inertial truth at interval end."""

    phase: Phase
    seconds: float
    dt: float
    gyro: np.ndarray
    force: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    attitude: Rotation
    acceleration: np.ndarray
    phase_seconds: float
    bias: np.ndarray | None = None
    body_rate: np.ndarray | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class Score:
    """Time-weighted RMS errors and aiding counts for one flight phase."""

    phase: Phase
    samples: int
    end_s: float
    altitude_m: float
    fixes: int
    stars: int
    attitude_deg: float
    acceleration_m_s2: float
    position_m: float
    velocity_m_s: float


def _attitude(phase: Phase, t: float, duration: float, angle: float) -> Rotation:
    # Prescribed body motion returns to the reference axes at each handoff.
    envelope = sin(pi * t / duration) ** 2
    if phase is Phase.ASCENT:
        angles = [
            0.6 * sin(0.04 * t) + 0.002 * sin(4 * t),
            0.35 * sin(0.02 * t),
            0.16 * sin(0.1 * t),
        ]
    elif phase is Phase.COAST:
        angles = [0.15 * sin(0.012 * t), 0.3 * sin(0.004 * t), 0.08 * sin(0.01 * t)]
    elif phase is Phase.RETRO:
        # Rotate about the thrust axis so the braking vector stays tangential.
        angles = [0.0, 0.08 * sin(0.8 * t), 0.0]
    elif phase is Phase.ENTRY:
        angles = [0.8 * sin(0.42 * t), 0.5 * sin(0.2 * t), 0.4 * sin(0.35 * t)]
    else:
        angles = [0.3 * sin(1.1 * t), 0.2 * sin(1.3 * t), 0.1 * sin(0.5 * t)]
    return Rotation.from_rotvec([0.0, 0.0, angle]) * Rotation.from_rotvec(
        envelope * np.asarray(angles)
    )


def _gravity(position: np.ndarray) -> np.ndarray:
    return -flight._MU * position / np.linalg.norm(position) ** 3


def _baseline(conditions: Conditions, hz: int) -> Iterator[Truth]:
    history = flight._history(conditions)
    impulse = np.zeros(3)
    start = flight._ascent(0.0)
    p, v = start.position, start.velocity
    elapsed = 0.0
    for phase, events in groupby(history, key=lambda e: e.phase):
        knots = list(events)
        times = np.cumsum([0.0, *[e.dt for e in knots]])
        duration = float(times[-1])
        # Keep the coarse reference knots only. Never interpolate across a
        # force discontinuity or approximate a circular arc by a chord.
        curve = CubicHermiteSpline(
            times,
            [p, *[e.truth.position for e in knots]],
            [v, *[e.truth.velocity for e in knots]],
        )
        previous = 0.0
        for i in range(1, ceil(duration * hz) + 1):
            t = min(i / hz, duration)
            dt = t - previous
            if phase is Phase.ASCENT:
                point = flight._ascent(t)
                pos, vel, angle = point.position, point.velocity, point.angle
                # Cross-track excursion with zero endpoint speed.
                pos[2] = 500 * sin(pi * t / duration) ** 2
                vel[2] = 500 * pi / duration * sin(2 * pi * t / duration)
            elif phase is Phase.COAST:
                angle = flight._TURN + flight._RATE * t
                point = flight._polar(
                    flight._RADIUS, 0.0, flight._RADIUS * flight._RATE, angle
                )
                pos, vel = point.position, point.velocity
            else:
                pos, vel, angle = curve(t), curve(t, 1), flight._TURN
            attitude = _attitude(phase, t, duration, angle)
            acceleration = (vel - v) / dt
            if phase is not Phase.COAST:
                impulse = impulse + (vel - v) - 0.5 * dt * (_gravity(p) + _gravity(pos))
            yield Truth(
                phase=phase,
                seconds=elapsed + t,
                phase_seconds=t,
                dt=dt,
                position=pos,
                velocity=vel,
                attitude=attitude,
                acceleration=acceleration,
                impulse=impulse,
            )
            p, v, previous = pos, vel, t
        elapsed += duration


def samples(mission: Mission, *, capture_bias: bool = False) -> Iterator[Sample]:
    """Drive one sensor realization from prescribed or integrated flight truth."""
    conditions = Conditions(
        orbits=mission.orbits,
        lifting=mission.lifting,
        inflation_s=mission.inflation_s,
        canopy_stress=mission.canopy_stress,
        canopy_profile=mission.canopy_profile,
    )
    generate = powered if mission.powered else _baseline
    cfg = load_example_profile(mission.profile).config
    scale = imu.OutputScale.from_config(cfg)
    sensor = ImuModel(cfg, rng=default_rng(SeedSequence(mission.seed, spawn_key=(0,))))
    impulse = np.zeros(3)
    sensor.measure(0.0, impulse, np.eye(3))
    for truth in generate(conditions, mission.hz):
        reading = sensor.measure(
            truth.seconds, truth.impulse, truth.attitude.as_matrix()
        )
        bias = None
        if capture_bias:
            snapshot = sensor.snapshot()
            bias = np.concatenate(
                [
                    np.add(
                        snapshot.accelerometer_turn_on_bias,
                        snapshot.accelerometer_bias,
                    ),
                    np.add(snapshot.gyroscope_turn_on_bias, snapshot.gyroscope_bias),
                ]
            )
            for component in snapshot.accelerometer_flicker_states:
                bias[:3] += component
            for component in snapshot.gyroscope_flicker_states:
                bias[3:] += component
        yield Sample(
            bias=bias,
            phase=truth.phase,
            seconds=truth.seconds,
            phase_seconds=truth.phase_seconds,
            dt=truth.dt,
            gyro=reading.angular_rate / scale.gyro,
            force=reading.acceleration / scale.accel,
            position=truth.position,
            velocity=truth.velocity,
            attitude=truth.attitude,
            acceleration=truth.acceleration,
            body_rate=truth.body_rate,
        )


def _initial_state(seed: int) -> eskf.State:
    init = default_rng(SeedSequence(seed, spawn_key=(1,)))
    start = flight._ascent(0.0)
    base = imu.navigation_initial(init, velocity=start.velocity)
    return replace(base, position=tuple(start.position + base.position))


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class _Fix:
    position: np.ndarray
    velocity: np.ndarray


class Aiding(StrEnum):
    """External measurement availability in the entry phase."""

    STANDARD = "standard"
    TRACKER_GAP = "tracker-gap"
    UNAIDED = "unaided"

    def withheld(self, sample: Sample, *, tracker: bool) -> bool:
        """Keep the usual 30 s tracker gap or extend the blackout to 300 s."""
        if sample.phase != Phase.ENTRY:
            return False
        if not tracker and self != Aiding.UNAIDED:
            return False
        return 600 <= sample.phase_seconds < (630 if self == Aiding.STANDARD else 900)


class _Aiding:
    """Draw scheduled fixes at the first estimator epoch reaching each deadline."""

    star_std = 0.005

    def __init__(self, mission: Mission, schedule: Aiding = Aiding.STANDARD) -> None:
        seed = mission.seed
        self.minimum_radius = flight._R + mission.star_min_altitude_m
        self.schedule = Aiding(schedule)
        self._fix = default_rng(SeedSequence(seed, spawn_key=(2,)))
        self._star = default_rng(SeedSequence(seed, spawn_key=(3,)))
        self._next_fix = 1.0
        self._next_star = 2.0

    def fix(self, sample: Sample) -> _Fix | None:
        if sample.seconds < self._next_fix:
            return None
        self._next_fix += 1.0
        position = sample.position + self._fix.normal(0.0, 3.0, 3)
        velocity = sample.velocity + self._fix.normal(0.0, 0.15, 3)
        if self.schedule.withheld(sample, tracker=False) or (
            sample.phase is Phase.COAST
            and 600 <= sample.phase_seconds % flight._PERIOD < 660
        ):
            return None
        return _Fix(position=position, velocity=velocity)

    def star(self, sample: Sample) -> hamilton.Quaternion | None:
        if sample.seconds < self._next_star:
            return None
        self._next_star += 2.0
        reading = sample.attitude * Rotation.from_rotvec(
            self._star.normal(0.0, self.star_std, 3)
        )
        # Simulate sensor availability after consuming the scheduled draw.
        if np.linalg.norm(sample.position) < self.minimum_radius:
            return None
        if self.schedule.withheld(sample, tracker=True):
            return None
        return hamilton.from_xyzw(reading.as_quat())


def run(mission: Mission = Mission()) -> list[Score]:
    """Propagate one joint ESKF through all phases without truth resets."""
    aiding = _Aiding(mission)
    state = _initial_state(mission.seed)
    results = []
    for phase, history in groupby(samples(mission), key=lambda s: s.phase):
        count = fixes = stars = 0
        duration = angle = accel = position = velocity = 0.0
        for sample in history:
            count += 1
            dt = sample.dt
            duration += dt
            # Estimate gravity at mid-interval from navigation state only.
            mid = np.asarray(state.position) + 0.5 * dt * np.asarray(state.velocity)
            model = eskf.SpecificForce(
                accel=tuple(sample.force),
                gravity=tuple(_gravity(mid)),
                accel_std=imu.ACCEL_DENSITY / sqrt(dt),
            )
            delta = model.acceleration(state) - sample.acceleration
            accel += dt * float(delta @ delta)
            state = eskf.predict(
                state,
                gyro=sample.gyro,
                accel=model.accel,
                gravity=model.gravity,
                dt=dt,
                accel_std=model.accel_std,
                gyro_std=imu.GYRO_DENSITY / sqrt(dt),
                accel_walk_std=imu.ACCEL_WALK,
                gyro_walk_std=imu.BIAS_WALK,
            )
            fix = aiding.fix(sample)
            if fix is not None:
                state = eskf.observe_position(state, fix.position, std=3.0)
                state = eskf.observe_velocity(state, fix.velocity, std=0.15)
                fixes += 1
            star = aiding.star(sample)
            if star is not None:
                state = eskf.observe_attitude(state, star, std=aiding.star_std)
                stars += 1
            estimate = Rotation.from_quat(hamilton.to_xyzw(state.attitude))
            angle += dt * float((estimate.inv() * sample.attitude).magnitude() ** 2)
            position += dt * float(np.sum((sample.position - state.position) ** 2))
            velocity += dt * float(np.sum((sample.velocity - state.velocity) ** 2))
        np.linalg.cholesky(state.covariance)
        results.append(
            Score(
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
    return results


def _main() -> None:
    parser = ArgumentParser(description=__doc__)
    defaults = Mission()
    parser.add_argument(
        "--orbits", type=int, choices=flight.ORBIT_COUNTS, default=defaults.orbits
    )
    parser.add_argument("--hz", type=int, default=defaults.hz)
    parser.add_argument("--profile", default=defaults.profile)
    parser.add_argument("--seed", type=int, default=defaults.seed)
    parser.add_argument("--powered", action="store_true")
    parser.add_argument(
        "--star-min-altitude-m",
        type=float,
        default=Mission().star_min_altitude_m,
        help="Minimum altitude for simulated star fixes in meters (default 80000)",
    )
    args = parser.parse_args()
    mission = Mission(
        orbits=args.orbits,
        hz=args.hz,
        profile=args.profile,
        seed=args.seed,
        star_min_altitude_m=args.star_min_altitude_m,
        powered=args.powered,
    )
    print(
        dumps(
            {"mission": asdict(mission), "scores": [asdict(s) for s in run(mission)]},
            allow_nan=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    _main()
