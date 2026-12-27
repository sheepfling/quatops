"""Stream six-axis IMU data and reconstruct a synthetic orbital flight."""

from argparse import ArgumentParser
from collections.abc import Iterator
from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from itertools import groupby
from json import dumps
from math import ceil, degrees, isfinite, pi, sin, sqrt

import numpy as np
from numpy.random import SeedSequence, default_rng
from scipy.interpolate import CubicHermiteSpline
from scipy.spatial.transform import Rotation

from qualification import _imu_study as imu
from qualification import friendship as flight
from qualification._flight_dynamics import LaunchVehicle, Stage, powered
from qualification.canopy_truth import CanopyProfile
from qualification.experiment import Experiment, Receiver, Sample, Sensors
from qualification.friendship import CanopyStress, Conditions, Phase
from qualification.inertial import Inertial
from qualification.trajectory import Truth
from quatops.python import hamilton
from quatops_estimation import eskf

__all__ = [
    "Aiding",
    "Flight",
    "LaunchVehicle",
    "Mission",
    "Sample",
    "Score",
    "Stage",
    "experiment",
    "gravity",
    "initial_state",
    "run",
    "samples",
]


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
    vehicle: LaunchVehicle | None = None
    canopy_stress: CanopyStress = CanopyStress.NONE
    canopy_profile: CanopyProfile | None = None
    star_min_altitude_m: float = 80000.0

    def vehicle_json(self) -> str:
        """Serialize custom hardware for replay. Empty denotes the original preset."""
        return (
            dumps(asdict(self.vehicle), sort_keys=True, allow_nan=False)
            if self.vehicle
            else ""
        )

    def __post_init__(self) -> None:
        if not isfinite(self.star_min_altitude_m) or self.star_min_altitude_m < 0:
            raise ValueError("star minimum altitude must be finite and nonnegative")
        if self.vehicle is not None and not self.powered:
            raise ValueError("custom hardware requires powered flight")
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


def gravity(position: np.ndarray) -> np.ndarray:
    """Return central gravity in m/s² at a geocentric inertial position in meters."""
    return -flight._MU * position / np.linalg.norm(position) ** 3


def _baseline(conditions: Conditions, hz: int) -> Iterator[Truth[Phase]]:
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
                impulse = impulse + (vel - v) - 0.5 * dt * (gravity(p) + gravity(pos))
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


@dataclass(frozen=True, slots=True, kw_only=True)
class _Visibility:
    schedule: Aiding
    minimum_radius: float

    def __call__(self, sample: Sample[Phase], tracker: bool) -> bool:
        if self.schedule.withheld(sample, tracker=tracker):
            return True
        if tracker:
            return bool(np.linalg.norm(sample.position) < self.minimum_radius)
        return (
            sample.phase is Phase.COAST
            and 600 <= sample.phase_seconds % flight._PERIOD < 660
        )


class _Aiding(Receiver[Phase]):
    """The block IMM requests fixes only at eligible block endpoints."""

    star_std = Sensors().star_std

    def __init__(self, mission: Mission, schedule: Aiding = Aiding.STANDARD) -> None:
        setup = experiment(mission, schedule=schedule)
        super().__init__(setup.sensors, seed=mission.seed, withheld=setup.withheld)


@dataclass(frozen=True, slots=True, kw_only=True)
class Flight:
    """Orbital trajectory using powered hardware or the prescribed baseline."""

    conditions: Conditions
    vehicle: LaunchVehicle | None = None

    @property
    def initial_attitude(self) -> Rotation:
        """The launch starts aligned with the inertial axes."""
        return Rotation.identity()

    def __call__(self, hz: int) -> Iterator[Truth[Phase]]:
        """Sample the selected dynamics without reading instrument settings."""
        if self.vehicle is None:
            return _baseline(self.conditions, hz)
        return powered(self.conditions, hz, self.vehicle)


def experiment(
    mission: Mission, *, schedule: Aiding = Aiding.STANDARD
) -> Experiment[Phase]:
    """Assemble the orbital preset without exposing its phases to the estimator."""
    conditions = Conditions(
        orbits=mission.orbits,
        lifting=mission.lifting,
        inflation_s=mission.inflation_s,
        canopy_stress=mission.canopy_stress,
        canopy_profile=mission.canopy_profile,
    )
    vehicle = (mission.vehicle or LaunchVehicle()) if mission.powered else None
    return Experiment(
        trajectory=Flight(conditions=conditions, vehicle=vehicle),
        sensors=Sensors(hz=mission.hz, profile=mission.profile),
        withheld=_Visibility(
            schedule=Aiding(schedule),
            minimum_radius=flight._R + mission.star_min_altitude_m,
        ),
    )


def samples(mission: Mission, *, capture_bias: bool = False) -> Iterator[Sample[Phase]]:
    """Stream the same preset used by the flight bank and archived comparisons."""
    yield from experiment(mission).samples(seed=mission.seed, capture_bias=capture_bias)


def initial_state(seed: int) -> eskf.State:
    """Draw a repeatable launch estimate independently of the sensor streams."""
    init = default_rng(SeedSequence(seed, spawn_key=(1,)))
    start = flight._ascent(0.0)
    base = imu.navigation_initial(init, velocity=start.velocity)
    return replace(base, position=tuple(start.position + base.position))


def run(mission: Mission = Mission()) -> list[Score]:
    """Propagate one joint ESKF through all phases without truth resets."""
    estimator = Inertial(gravity=gravity)
    state = initial_state(mission.seed)
    stream = experiment(mission).run(seed=mission.seed, initial=state, step=estimator)
    results = []
    for phase, history in groupby(stream, key=lambda r: r.reference.phase):
        count = fixes = stars = 0
        duration = angle = accel = position = velocity = 0.0
        for result in history:
            sample = result.reference
            count += 1
            dt = sample.dt
            duration += dt
            delta = (
                estimator.model(state, result.inputs).acceleration(state)
                - sample.acceleration
            )
            accel += dt * float(delta @ delta)
            state = result.estimate
            fixes += int(result.inputs.fix is not None)
            stars += int(result.inputs.star is not None)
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
