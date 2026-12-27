"""Coupled synthetic launch vehicle and capsule dynamics in inertial SI axes."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from math import ceil, cos, isfinite, pi, sin, sqrt
from typing import ClassVar

import numpy as np
from scipy.integrate import solve_ivp
from scipy.spatial.transform import Rotation

from qualification import friendship as flight
from qualification.friendship import CanopyStress, Conditions, Phase
from qualification.trajectory import Truth
from quatops.numpy.hamilton.wxyz import to_xyzw
from quatops.python import hamilton

# Integrator layout: inertial position, velocity, Hamilton body-to-world
# quaternion, body rate and accumulated non-gravitational inertial impulse.
_P = slice(0, 3)
_V = slice(3, 6)
_Q = slice(6, 10)
_W = slice(10, 13)
_DV = slice(13, 16)
_NORMAL = np.array([0.0, -sin(0.61), cos(0.61)])


@dataclass(frozen=True, slots=True, kw_only=True)
class Stage:
    """One launch burn with mass in kg, flow in kg/s and pitch in radians."""

    mass: float
    flow: float
    exhaust: float
    duration: float
    pitch_start: float
    pitch_end: float
    inertia: hamilton.Vector

    def __post_init__(self) -> None:
        _positive(self.mass, self.flow, self.duration, self.exhaust, *self.inertia)
        if self.flow * self.duration >= self.mass:
            raise ValueError("stage must retain positive mass at cutoff")
        if not isfinite(self.pitch_start) or not isfinite(self.pitch_end):
            raise ValueError("pitch must be finite")


def _positive(*values: float) -> None:
    if any(not isfinite(x) or x <= 0 for x in values):
        raise ValueError("expected positive finite vehicle parameters")


# Fixed pitch endpoints and second-stage flow were fitted offline to a
# 200 x 300 km target orbit. No online fit or state replacement at cutoff.
_STAGES = (
    Stage(
        mass=130000,
        flow=600,
        exhaust=2850,
        duration=150,
        pitch_start=0.0,
        pitch_end=1.11335225,
        inertia=(2e5, 9e6, 9e6),
    ),
    Stage(
        mass=31000,
        flow=95.1237316,
        exhaust=3260,
        duration=270,
        pitch_start=1.11335225,
        pitch_end=1.65503823,
        inertia=(5e4, 8e5, 8e5),
    ),
)


@dataclass(frozen=True, slots=True, kw_only=True)
class LaunchVehicle:
    """Powered truth hardware. Drag coefficients multiply density and speed squared."""

    stages: tuple[Stage, ...] = _STAGES
    capsule_inertia: hamilton.Vector = (620.0, 850.0, 740.0)
    capsule_drag: float = flight._DRAG
    canopy_drag: float = flight.CANOPY_DRAG
    deployment_altitude_m: float = 3000.0
    line_arm_m: float = 0.03

    def __post_init__(self) -> None:
        if not isfinite(self.line_arm_m) or self.line_arm_m < 0:
            raise ValueError("canopy lever arm must be finite and nonnegative")
        if not self.stages:
            raise ValueError("at least one launch stage is required")
        _positive(
            *self.capsule_inertia,
            self.capsule_drag,
            self.canopy_drag,
            self.deployment_altitude_m,
        )


_DEFAULT = LaunchVehicle()


def initial() -> np.ndarray:
    launch = flight._ascent(0.0)
    return np.concatenate(
        [launch.position, launch.velocity, [1.0, 0.0, 0.0, 0.0], np.zeros(6)]
    )


def _unit(v: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    if norm < 1e-12:
        raise ArithmeticError("degenerate flight guidance axis")
    return v / norm


def _cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.asarray(hamilton.skew_matrix(a)) @ b


def _body_rate(
    omega: np.ndarray, inertia: np.ndarray, torque: np.ndarray
) -> np.ndarray:
    return (torque - _cross(omega, inertia * omega)) / inertia


def _smooth(u: float) -> float:
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


def _wind_ramp(seconds: float) -> float:
    return _smooth(seconds / 4)


def _east(up: np.ndarray) -> np.ndarray:
    east = np.array([-up[1], up[0], 0.0])
    return _unit(east) if np.linalg.norm(east) > 1e-12 else np.array([0.0, 1.0, 0.0])


def _rhs(
    t: float,
    y: np.ndarray,
    phase: Phase,
    conditions: Conditions,
    stage: Stage | None,
    vehicle: LaunchVehicle = _DEFAULT,
) -> np.ndarray:
    p, v, q, omega = y[_P], y[_V], y[_Q], y[_W]
    radius = float(np.linalg.norm(p))
    up = p / radius
    rotation = np.asarray(hamilton.to_rotation_matrix(hamilton.normalize(q)))
    relative = v - flight._SPIN * np.array([-p[1], p[0], 0.0])
    stress = conditions.canopy_stress if phase == Phase.CHUTE else CanopyStress.NONE
    if stress in (CanopyStress.WIND, CanopyStress.COMBINED):
        if conditions.canopy_profile is None:
            relative -= _east(up) * _wind_ramp(t) * (5 + 1.5 * sin(2 * pi * t / 30))
        else:
            wind = conditions.canopy_profile.wind(t)
            east = _east(up)
            relative -= _wind_ramp(t) * (
                wind.east * east + wind.north * _cross(up, east)
            )
    speed = float(np.linalg.norm(relative))
    height = radius - flight._R
    inertia = np.asarray(vehicle.capsule_inertia)
    gain = 0.35
    target = None
    side = 0.0
    if stage is not None:
        inertia = np.asarray(stage.inertia)
        gain = 0.8
        mass = stage.mass - stage.flow * t
        pitch = (
            stage.pitch_start
            + (stage.pitch_end - stage.pitch_start) * t / stage.duration
        )
        heading = _unit(_cross(_NORMAL, up))
        target = np.column_stack(
            [
                cos(pitch) * up + sin(pitch) * heading,
                cos(pitch) * heading - sin(pitch) * up,
                _cross(up, heading),
            ]
        )
        force = (
            rotation[:, 0] * stage.exhaust * stage.flow / mass
            - 2.0
            * conditions.density_scale
            * flight._ASCENT.density(height)
            * speed
            * relative
            / mass
        )
    elif phase in (Phase.COAST, Phase.RETRO):
        tangent = _unit(v - up * (up @ v))
        target = np.column_stack([up, tangent, _cross(up, tangent)])
        gain = 0.08
        force = (
            -rotation[:, 1] * conditions.thrust_n / (conditions.mass_kg - t)
            if phase == Phase.RETRO
            else np.zeros(3)
        )
    else:
        coefficient = vehicle.capsule_drag
        if phase == Phase.CHUTE:
            u = min(1.0, t / conditions.inflation_s) if conditions.inflation_s else 1.0
            area = _smooth(u)
            if stress in (CanopyStress.ASYMMETRIC, CanopyStress.COMBINED):
                left = _smooth(u / 0.75)
                right = _smooth((u - 0.25) / 0.75)
                area = 0.5 * (left + right)
                side = 0.12 * (left - right)
            if stress in (CanopyStress.SWING, CanopyStress.COMBINED):
                if conditions.canopy_profile is None:
                    side += 0.06 * area * sin(2 * pi * t / 6)
                else:
                    side += area * conditions.canopy_profile.swing(t)
            coefficient += (vehicle.canopy_drag - coefficient) * area
        force = (
            -coefficient
            * conditions.density_scale
            * flight._CAPSULE.density(height)
            * speed
            * relative
        )
        if phase == Phase.ENTRY and speed > 800:
            flow = relative / speed
            normal = _unit(up - flow * (up @ flow))
            bank = flight._bank_angle(speed) if conditions.lifting else 0.0
            axis = cos(bank) * normal + sin(bank) * _cross(flow, normal)
            target = np.column_stack([axis, flow, _cross(axis, flow)])
            if conditions.lifting:
                body = rotation[:, 0]
                force += (
                    flight._lift_ratio(speed)
                    * np.linalg.norm(force)
                    * _unit(body - flow * (body @ flow))
                )
    # A torque servo follows the commanded frame. No attitude reset at staging.
    torque = -2.0 * gain * omega * inertia
    if side and speed > 0:
        # Prescribed line loading. A transverse force turns the trajectory
        # without adding air-relative power. A short effective lever arm
        # also excites the rigid body through the existing torque dynamics.
        north = _cross(up, _east(up))
        flow = relative / speed
        lateral = side * np.linalg.norm(force) * (north - (north @ flow) * flow)
        force += lateral
        torque += (
            conditions.mass_kg * vehicle.line_arm_m * (rotation.T @ _cross(up, lateral))
        )
    if target is not None:
        error = hamilton.to_rotvec(hamilton.from_rotation_matrix(rotation.T @ target))
        torque += gain**2 * inertia * error
    return np.concatenate(
        [
            v,
            force - flight._MU * p / radius**3,
            hamilton.quaternion_derivative(q, omega),
            _body_rate(omega, inertia, torque),
            force,
        ]
    )


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Arc:
    phase: Phase
    duration: float
    evaluate: Callable[[np.ndarray], np.ndarray]


@dataclass(frozen=True, slots=True, kw_only=True)
class _Descent:
    """Terminal descending altitude crossing for solve_ivp."""

    altitude: float
    terminal: ClassVar[bool] = True
    direction: ClassVar[int] = -1

    def __call__(self, t: float, y: np.ndarray) -> float:
        return float(np.linalg.norm(y[_P]) - flight._R - self.altitude)


def _arc(
    start: np.ndarray,
    phase: Phase,
    conditions: Conditions,
    duration: float,
    stage: Stage | None = None,
    *,
    vehicle: LaunchVehicle = _DEFAULT,
) -> Arc:
    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        return _rhs(t, y, phase, conditions, stage, vehicle)

    threshold = vehicle.deployment_altitude_m if phase == Phase.ENTRY else 0.0

    landing = phase in (Phase.ENTRY, Phase.CHUTE)
    solution = solve_ivp(
        rhs,
        (0.0, duration),
        start,
        method="DOP853",
        rtol=1e-9,
        atol=1e-10,
        dense_output=True,
        events=_Descent(altitude=threshold) if landing else None,
        max_step=2.0 if landing else np.inf,
    )
    if not solution.success or (landing and solution.status != 1):
        raise ArithmeticError(f"{phase} failed to reach endpoint: {solution.message}")
    return Arc(phase=phase, duration=float(solution.t[-1]), evaluate=solution.sol)


def arcs(conditions: Conditions, vehicle: LaunchVehicle = _DEFAULT) -> Iterator[Arc]:
    """Propagate each arc from the preceding solution without resetting navigation."""
    y = initial()
    for stage in vehicle.stages:
        segment = _arc(
            y, Phase.ASCENT, conditions, stage.duration, stage, vehicle=vehicle
        )
        yield segment
        y = segment.evaluate(np.array([segment.duration]))[:, 0]
    r = np.linalg.norm(y[_P])
    a = 1.0 / (2.0 / r - y[_V] @ y[_V] / flight._MU)
    if a <= 0:
        raise ArithmeticError("insertion did not yield a bound orbit")
    period = 2 * pi * sqrt(a**3 / flight._MU)
    for phase in (Phase.COAST, Phase.RETRO, Phase.ENTRY, Phase.CHUTE):
        if phase == Phase.COAST:
            duration = period * conditions.orbits
        elif phase == Phase.RETRO:
            duration = 36.0
        else:
            duration = 4000.0  # Safety limit for the terminal altitude events.
        segment = _arc(y, phase, conditions, duration, vehicle=vehicle)
        yield segment
        y = segment.evaluate(np.array([segment.duration]))[:, 0]


def powered(
    conditions: Conditions, hz: int, vehicle: LaunchVehicle = _DEFAULT
) -> Iterator[Truth[Phase]]:
    elapsed = age = 0.0
    phase = Phase.ASCENT
    velocity = flight._ascent(0.0).velocity
    for arc in arcs(conditions, vehicle):
        if phase != arc.phase:
            phase = arc.phase
            age = 0.0
        times = np.arange(1, ceil(arc.duration * hz) + 1) / hz
        times[-1] = arc.duration
        previous = 0.0
        states = arc.evaluate(times).T
        rotations = Rotation.from_quat(to_xyzw(states[:, _Q]))
        for t, state, attitude in zip(times, states, rotations, strict=True):
            dt = float(t) - previous
            yield Truth(
                phase=phase,
                seconds=elapsed + float(t),
                phase_seconds=age + float(t),
                dt=dt,
                position=state[_P],
                velocity=state[_V],
                attitude=attitude,
                body_rate=state[_W],
                acceleration=(state[_V] - velocity) / dt,
                impulse=state[_DV],
            )
            velocity = state[_V]
            previous = float(t)
        elapsed += arc.duration
        age += arc.duration
