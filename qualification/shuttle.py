"""A synthetic Shuttle stack, orbital transfer and winged return in inertial SI axes."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from enum import StrEnum
from functools import partial
from math import ceil, cos, isfinite, pi, radians, sin, sqrt
from typing import ClassVar

import numpy as np
from scipy.integrate import solve_ivp
from scipy.interpolate import PchipInterpolator
from scipy.spatial.transform import Rotation, RotationSpline

from qualification._flight_geometry import cross, east_at, smoothstep, unit
from qualification.orbital import (
    MU,
    RADIUS,
    atmosphere,
    gravity,
    surface_velocity,
    up_at,
)
from qualification.trajectory import Truth, sample_times
from qualification.winged import (
    APPROACH_M,
    ENTRY_M,
    FLARE_M,
    TERMINAL_M,
    Airframe,
    Approach,
    Runway,
    Touchdown,
)
from quatops.python import hamilton

__all__ = ["Motor", "Orbiter", "Phase", "Plan", "Shuttle"]

# Solver state is position, velocity, accumulated non-gravitational impulse
# per unit mass, mass still attached to the orbiter and signed bank angle.
_P = slice(0, 3)
_V = slice(3, 6)
_IMPULSE = slice(6, 9)
_MASS = 9
_BANK = 10
_AIR = atmosphere(0.0)
_AIRFRAME = Airframe()
_APPROACH = Approach()


class Phase(StrEnum):
    """Contiguous physical arcs. A label belongs to the interval just completed."""

    BOOST = "boost"
    MAIN = "main"
    TANK = "tank"
    CLEARANCE = "clearance"
    OMS1 = "oms1"
    TRANSFER = "transfer"
    OMS2 = "oms2"
    ORBIT = "orbit"
    DEORBIT = "deorbit"
    RETURN = "return"
    ENTRY = "entry"
    ALIGNMENT = "alignment"
    APPROACH = "approach"
    FLARE = "flare"


_DESCENT = {
    Phase.ENTRY: TERMINAL_M,
    Phase.ALIGNMENT: APPROACH_M,
    Phase.APPROACH: FLARE_M,
    Phase.FLARE: 0.0,
}


def _positive(*values: float) -> None:
    if any(not isfinite(v) or v <= 0 for v in values):
        raise ValueError("expected positive finite masses, speeds and times")


@dataclass(frozen=True, slots=True, kw_only=True)
class Motor:
    """Aggregate propulsion group with a single burn and a discarded dry mass.

    The two solids form one group. For the main engines dry mass is
    the external tank. Engine hardware stays with the orbiter.
    """

    propellant_kg: float
    dry_kg: float
    duration_s: float
    vacuum_m_s: float
    sea_level_loss_m_s: float

    def __post_init__(self) -> None:
        _positive(self.propellant_kg, self.dry_kg, self.duration_s, self.vacuum_m_s)
        if not 0 <= self.sea_level_loss_m_s < self.vacuum_m_s:
            raise ValueError("invalid sea-level exhaust loss")

    def thrust(self, flow_kg_s: float, density: float) -> float:
        """Return effective thrust in N with a density-dependent exhaust correction."""
        return flow_kg_s * (self.vacuum_m_s - self.sea_level_loss_m_s * density / 1.225)


@dataclass(frozen=True, slots=True, kw_only=True)
class Orbiter:
    """Orbiter wet mass at tank separation, paired OMS engines and lifting airframe."""

    mass_kg: float = 104000.0
    thrust_n: float = 53400.0
    flow_kg_s: float = 17.6
    airframe: Airframe = _AIRFRAME

    def __post_init__(self) -> None:
        _positive(self.mass_kg, self.thrust_n, self.flow_kg_s)


@dataclass(frozen=True, slots=True, kw_only=True)
class Plan:
    """Fixed launch azimuth, coast and finite burn times for the reference stack.

    The orbital dwell includes complete revolutions and a phasing coast.
    Changing the vehicle does not retarget guidance or move the runway.
    """

    heading_deg: float = 77.0
    oms1_s: float = 115.0
    transfer_s: float = 1932.0
    oms2_s: float = 81.0
    orbits: int = 1
    phasing_s: float = 1416.007
    deorbit_s: float = 175.0
    approach: Approach = _APPROACH

    def __post_init__(self) -> None:
        _positive(self.oms1_s, self.oms2_s, self.transfer_s, self.deorbit_s)
        if not 0 <= self.heading_deg < 360 or not 0 <= self.phasing_s < float("inf"):
            raise ValueError("invalid launch heading or phasing coast")
        if type(self.orbits) is not int or self.orbits < 1:
            raise ValueError("expected at least one complete orbit")


@dataclass(frozen=True, slots=True, kw_only=True)
class Shuttle:
    """Launch from a rotating pad and fly to first main-gear contact.

    The two motor groups burn in parallel until solid separation. Changing
    either duration stretches its normalized thrust program. Aerodynamic
    guidance has no access to GPS, inertial errors or filter state.
    """

    boosters: Motor = Motor(
        propellant_kg=1002000,
        dry_kg=178000,
        duration_s=132,
        vacuum_m_s=2714.27441,
        sea_level_loss_m_s=210,
    )
    main: Motor = Motor(
        propellant_kg=719500,
        dry_kg=26500,
        duration_s=512,
        vacuum_m_s=4129.55385,
        sea_level_loss_m_s=700,
    )
    orbiter: Orbiter = Orbiter()
    plan: Plan = Plan()

    def __post_init__(self) -> None:
        if self.boosters.duration_s >= self.main.duration_s:
            raise ValueError("boosters must separate before main engine cutoff")
        duration = self.plan.oms1_s + self.plan.oms2_s + self.plan.deorbit_s
        if self.orbiter.mass_kg <= duration * self.orbiter.flow_kg_s:
            raise ValueError("orbital burns exhaust the orbiter mass")

    @property
    def initial_position(self) -> np.ndarray:
        """Return the rotating pad position in meters at time zero."""
        return RADIUS * up_at(28.6, -80.6, 0.0)

    @property
    def initial_attitude(self) -> Rotation:
        """Return the body-to-inertial launch attitude with nose up."""
        return _Ascent(self).attitude(self.initial_position, 0.0)

    def contact(self, runway: Runway) -> Touchdown:
        """Score the unsampled dynamics against a strip without constructing IMU history."""
        final = list(_arcs(self, _Ascent(self)))[-1]
        state = final.evaluate(np.array([final.duration]))[:, 0]
        return runway.contact(state[_P], state[_V], final.start + final.duration)

    def __call__(self, hz: int) -> Iterator[Truth[Phase]]:
        """Sample the same continuous flight at any requested IMU rate."""
        if type(hz) is not int or hz <= 0:
            raise ValueError("expected positive integer sampling rate")
        yield from _sample(self, hz)


def _attitude(nose: np.ndarray, right: np.ndarray) -> Rotation:
    # Right-handed body +x nose, +y starboard, +z belly.
    return Rotation.from_matrix(np.column_stack([nose, right, cross(nose, right)]))


def _profile(
    motor: Motor, times: list[float], levels: list[float]
) -> PchipInterpolator:
    """Scale the throttle curve to consume the stated propellant exactly."""
    ticks = np.array(times) * (motor.duration_s / times[-1])
    rate = PchipInterpolator(ticks, levels)
    return PchipInterpolator(
        ticks,
        np.array(levels) * motor.propellant_kg / rate.integrate(0.0, motor.duration_s),
    )


class _Ascent:
    def __init__(self, vehicle: Shuttle) -> None:
        self.vehicle = vehicle
        self.solids = _profile(
            vehicle.boosters,
            [0, 23, 55, 80, 108, 117, 126, 132],
            [1.18, 1.22, 0.86, 1.0, 0.95, 0.76, 0.25, 0.0],
        )
        self.main = _profile(
            vehicle.main,
            [0, 32, 48, 65, 82, 430, 460, 480, 500, 512],
            [1, 1, 0.7, 0.7, 1, 1, 0.98, 0.84, 0.68, 0.58],
        )
        # Pitch from the local vertical, fitted offline for one synthetic stack.
        self.pitch = PchipInterpolator(
            np.array([0, 9, 35, 65, 132, 230, 360, 512])
            * (vehicle.main.duration_s / 512),
            np.radians([0, 0, 10, 30, 44.325829, 75.911163, 66.991393, 95]),
        )
        up = unit(vehicle.initial_position)
        east = east_at(up)
        az = radians(vehicle.plan.heading_deg)
        self.plane = cross(up, sin(az) * east + cos(az) * cross(up, east))

    def nose(self, position: np.ndarray, seconds: float) -> np.ndarray:
        up = unit(position)
        pitch = float(self.pitch(seconds))
        return up * cos(pitch) + unit(cross(self.plane, up)) * sin(pitch)

    def attitude(self, position: np.ndarray, seconds: float) -> Rotation:
        axis = self.nose(position, seconds)
        right = unit(cross(cross(self.plane, position), position))
        t = seconds * 512 / self.vehicle.main.duration_s
        roll = (pi / 2) * (1 + smoothstep((t - 8) / 24)) - pi * smoothstep(
            (t - 360) / 95
        )
        return _attitude(axis, cos(roll) * right + sin(roll) * cross(axis, right))

    def load(self, t: float, state: np.ndarray, *, boost: bool) -> np.ndarray:
        p = state[_P]
        rho = _AIR.density(float(np.linalg.norm(p)) - RADIUS)
        relative = state[_V] - surface_velocity(p)
        flow = float(self.main(t))
        thrust = self.vehicle.main.thrust(flow, rho)
        if boost:
            solids = float(self.solids(t))
            flow += solids
            thrust += self.vehicle.boosters.thrust(solids, rho)
        drag = (40 if boost else 15) * rho * np.linalg.norm(relative) * relative
        load = (self.nose(p, t) * thrust - drag) / state[_MASS]
        return _derivative(state, load, flow=flow)


def _derivative(
    state: np.ndarray, load: np.ndarray, *, flow: float = 0.0, roll: float = 0.0
) -> np.ndarray:
    return np.concatenate([state[_V], gravity(state[_P]) + load, load, [-flow, roll]])


def _tangent(state: np.ndarray) -> np.ndarray:
    up = unit(state[_P])
    return unit(state[_V] - up * (state[_V] @ up))


@dataclass(frozen=True, slots=True, kw_only=True)
class _Descent:
    altitude: float
    terminal: ClassVar[bool] = True
    direction: ClassVar[int] = -1

    def __call__(self, t: float, state: np.ndarray) -> float:
        return float(np.linalg.norm(state[_P])) - RADIUS - self.altitude


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class _Arc:
    phase: Phase
    start: float
    duration: float
    evaluate: Callable[[np.ndarray], np.ndarray]


def _period(state: np.ndarray) -> float:
    r = float(np.linalg.norm(state[_P]))
    v = state[_V]
    inv_a = 2 / r - (v @ v) / MU
    if inv_a <= 0:
        raise ValueError("orbital insertion did not yield a bound orbit")
    a = 1 / inv_a
    momentum = cross(state[_P], v)
    e = sqrt(max(0, 1 - (momentum @ momentum) / (MU * a)))
    if a * (1 - e) <= RADIUS + ENTRY_M:
        raise ValueError("orbital insertion leaves perigee below entry interface")
    return 2 * pi * sqrt(a**3 / MU)


def _rhs(
    t: float, y: np.ndarray, *, phase: Phase, elapsed: float, ascent: _Ascent
) -> np.ndarray:
    craft = ascent.vehicle.orbiter
    if phase in (Phase.BOOST, Phase.MAIN):
        return ascent.load(elapsed + t, y, boost=phase == Phase.BOOST)
    if phase in _DESCENT:
        glide = ascent.vehicle.plan.approach.glide(
            y[_P], y[_V], mass_kg=y[_MASS], bank_rad=y[_BANK], airframe=craft.airframe
        )
        return _derivative(y, glide.acceleration, roll=glide.bank_rate_rad_s)
    if phase in (Phase.OMS1, Phase.OMS2, Phase.DEORBIT):
        thrust = -craft.thrust_n if phase == Phase.DEORBIT else craft.thrust_n
        return _derivative(y, _tangent(y) * (thrust / y[_MASS]), flow=craft.flow_kg_s)
    return _derivative(y, np.zeros(3))


def _arcs(vehicle: Shuttle, ascent: _Ascent) -> Iterator[_Arc]:
    p = vehicle.initial_position
    booster, main, craft = vehicle.boosters, vehicle.main, vehicle.orbiter
    mass = (
        craft.mass_kg
        + main.dry_kg
        + main.propellant_kg
        + booster.dry_kg
        + booster.propellant_kg
    )
    state = np.concatenate([p, surface_velocity(p), np.zeros(3), [mass, 0.0]])
    elapsed = 0.0
    plan = vehicle.plan
    durations = {
        Phase.BOOST: booster.duration_s,
        Phase.MAIN: main.duration_s - booster.duration_s,
        Phase.TANK: 19.0,
        Phase.CLEARANCE: 41.0,
        Phase.OMS1: plan.oms1_s,
        Phase.TRANSFER: plan.transfer_s,
        Phase.OMS2: plan.oms2_s,
        Phase.DEORBIT: plan.deorbit_s,
    }
    for phase in Phase:
        event = None
        if phase == Phase.ORBIT:
            duration = _period(state) * plan.orbits + plan.phasing_s
        elif phase == Phase.RETURN or phase in _DESCENT:
            event = _Descent(altitude=_DESCENT.get(phase, ENTRY_M))
            duration = 3600.0  # Stop a missed encounter, never invent a landing.
        else:
            duration = durations[phase]

        sol = solve_ivp(
            partial(_rhs, phase=phase, elapsed=elapsed, ascent=ascent),
            (0, duration),
            state,
            method="DOP853",
            rtol=1e-11,
            atol=1e-9,
            dense_output=True,
            events=event,
            max_step=5.0 if phase in _DESCENT else 30.0,
        )
        if not sol.success or (event is not None and sol.status != 1):
            raise ArithmeticError(f"{phase} failed to reach endpoint: {sol.message}")
        duration = float(sol.t[-1])
        yield _Arc(phase=phase, start=elapsed, duration=duration, evaluate=sol.sol)
        state = sol.y[:, -1].copy()
        if phase == Phase.BOOST:
            state[_MASS] -= booster.dry_kg
        elif phase == Phase.TANK:
            state[_MASS] -= main.dry_kg
        elapsed += duration


def _entry_attitude(vehicle: Shuttle, state: np.ndarray) -> Rotation:
    glide = vehicle.plan.approach.glide(
        state[_P],
        state[_V],
        mass_kg=state[_MASS],
        bank_rad=state[_BANK],
        airframe=vehicle.orbiter.airframe,
    )
    alpha = glide.incidence_rad
    nose = cos(alpha) * glide.forward + sin(alpha) * glide.lift_axis
    return _attitude(nose, cross(glide.forward, glide.lift_axis))


def _space_attitude(state: np.ndarray, yaw: float = 0.0) -> Rotation:
    along = _tangent(state)
    right = cross(along, unit(state[_P]))
    return _attitude(
        cos(yaw) * along + sin(yaw) * right, cos(yaw) * right - sin(yaw) * along
    )


def _turn(start: Rotation, target: Rotation, progress: float) -> Rotation:
    q = hamilton.slerp(
        hamilton.from_xyzw(start.as_quat()),
        hamilton.from_xyzw(target.as_quat()),
        smoothstep(progress),
    )
    return Rotation.from_quat(hamilton.to_xyzw(q))


def _guidance(vehicle: Shuttle, ascent: _Ascent, arcs: list[_Arc]) -> RotationSpline:
    """Fit a continuous attitude on a clock independent of the sensor cadence."""
    times = [0.0]
    frames = [vehicle.initial_attitude]
    for arc in arcs:
        phase = arc.phase
        turn_start = frames[-1]
        # Resolve fast bank reversals and the flare. Orbital motion is smooth.
        spacing = (
            0.5 if phase in _DESCENT or phase in (Phase.BOOST, Phase.MAIN) else 5.0
        )
        knots = np.linspace(0, arc.duration, ceil(arc.duration / spacing) + 1)[1:]
        for t, state in zip(knots, arc.evaluate(knots).T, strict=True):
            if phase in (Phase.BOOST, Phase.MAIN):
                rotation = ascent.attitude(state[_P], arc.start + t)
            elif phase == Phase.TANK:
                rotation = turn_start
            elif phase == Phase.CLEARANCE:
                rotation = _turn(turn_start, _space_attitude(state), t / arc.duration)
            elif phase == Phase.ORBIT:
                # Face retrograde before lighting the OMS engines.
                yaw = pi * smoothstep(1 - (arc.duration - t) / 240)
                rotation = _space_attitude(state, yaw)
            elif phase == Phase.DEORBIT:
                rotation = _space_attitude(state, pi)
            elif phase == Phase.RETURN:
                target = _entry_attitude(vehicle, state)
                rotation = _turn(turn_start, target, t / 180) if t < 180 else target
            elif phase in _DESCENT:
                rotation = _entry_attitude(vehicle, state)
            else:
                rotation = _space_attitude(state)
            times.append(arc.start + t)
            frames.append(rotation)
    return RotationSpline(times, Rotation.concatenate(frames))


def _sample(vehicle: Shuttle, hz: int) -> Iterator[Truth[Phase]]:
    ascent = _Ascent(vehicle)
    arcs = list(_arcs(vehicle, ascent))
    orientation = _guidance(vehicle, ascent, arcs)
    velocity = surface_velocity(vehicle.initial_position)
    for arc in arcs:
        local = np.fromiter(sample_times(arc.duration, hz), dtype=float)
        epochs = arc.start + local
        attitudes = orientation(epochs)
        rates = orientation(epochs, 1)
        previous = 0.0
        for t, state, attitude, rate in zip(
            local, arc.evaluate(local).T, attitudes, rates, strict=True
        ):
            dt = float(t) - previous
            yield Truth(
                phase=arc.phase,
                seconds=arc.start + float(t),
                phase_seconds=float(t),
                dt=dt,
                position=state[_P],
                velocity=state[_V],
                attitude=attitude,
                body_rate=rate,
                acceleration=(state[_V] - velocity) / dt,
                impulse=state[_IMPULSE],
            )
            velocity = state[_V]
            previous = float(t)
