"""Synthetic orbital mission with a scheduled, measurement-updated IMM."""

from argparse import ArgumentParser
from collections.abc import Iterator
from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from functools import partial
from itertools import groupby
from json import dumps
from math import ceil, cos, expm1, hypot, isfinite, pi, sin, sqrt

import numpy as np
from numpy.random import default_rng
from numpy.typing import ArrayLike
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from qualification.canopy_truth import CanopyProfile
from quatops_estimation import eskf
from quatops_estimation.aerodynamics import (
    Aerodynamics,
    DensityLevel,
    LayeredAtmosphere,
)
from quatops_estimation.forces import BodyThrust, CentralGravity, TranslationalDynamics
from quatops_estimation.imm import Bank, Mode
from quatops_estimation.parameters import PiecewiseOU
from quatops_estimation.process_noise import WhiteNoise
from quatops_estimation.switching import TransitionModel

__all__ = [
    "CANOPY_DRAG",
    "CHANGE_START",
    "DRAG_BAND",
    "ORBIT_COUNTS",
    "PULSE_END",
    "BurnEstimate",
    "CanopyStress",
    "Conditions",
    "DragModel",
    "EntryModels",
    "FlightRates",
    "Phase",
    "Profile",
    "Score",
    "run",
]

_R = 6378137.0
_MU = 3.986004418e14
_ALT = 200000.0
_RADIUS = _R + _ALT
_RATE = sqrt(_MU / _RADIUS**3)
_SPIN = 7.292115e-5
_GRAVITY = CentralGravity(mu=_MU)
_BOOST = 400.0
_TURN = _BOOST * (_SPIN + _RATE) / 2
_RETRO = BodyThrust(thrust=(0.0, -4950.0, 0.0), mass=1510.0, mass_flow=1.0)
_PERIOD = 2 * pi / _RATE
ORBIT_COUNTS = range(1, 4)


class Profile(StrEnum):
    """Synthetic canopy changes timed from deployment in seconds."""

    STEADY = "steady"
    CYCLIC = "cyclic"
    PULSE = "pulse"
    SUSTAINED = "sustained"

    def multiplier(self, start: float, elapsed: float = 0.0) -> float:
        """Use the interval's left limit at step ends for discontinuous forcing."""
        if self == Profile.STEADY or start < CHANGE_START:
            return 1.0
        if self == Profile.CYCLIC:
            return 1.0 + 0.04 * sin(2 * pi * (start + elapsed - CHANGE_START) / 80.0)
        if self == Profile.PULSE and start >= PULSE_END:
            return 1.0
        return 1.15


CANOPY_DRAG = 0.055
DRAG_BAND = 0.05
CHANGE_START = 40.0
PULSE_END = 80.0


class DragModel(StrEnum):
    """Treatment of each mode's effective drag coefficient."""

    FIXED = "fixed"
    CONSTANT = "constant"
    OU = "ou"
    ADAPTIVE = "adaptive"
    IMM = "imm"


class EntryModels(StrEnum):
    """Coefficient families eligible during atmospheric entry."""

    CSAC = "csac"
    CVAC = "cvac"
    BOTH = "both"


class Phase(StrEnum):
    """Ordered truth labels and corresponding filter hypotheses."""

    ASCENT = "ascent"
    COAST = "coast"
    RETRO = "retro"
    ENTRY = "entry"
    CHUTE = "chute"


def _air(coefficient: float) -> LayeredAtmosphere:
    air = Aerodynamics.csac(coefficient=coefficient, density=1.225)
    shell = LayeredAtmosphere.standard(
        air=air, radius=_R, angular_velocity=(0.0, 0.0, _SPIN)
    )
    # Keep near-surface estimation errors and the last integration stage in domain.
    return replace(
        shell, levels=(DensityLevel(altitude=-1000.0, density=1.225), *shell.levels)
    )


_DRAG = 0.002
_AIR_NOISE = 0.005
_CAPSULE = _air(_DRAG)
_VECTOR = replace(
    _CAPSULE,
    air=Aerodynamics.cvac(
        frame="vtc", coefficient=(-_DRAG, 0.0, 0.0), density=_CAPSULE.air.density
    ),
)
_CANOPY = _air(CANOPY_DRAG)
_ASCENT = _air(0.00008)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class _Point:
    position: np.ndarray
    velocity: np.ndarray
    angle: float


@dataclass(frozen=True, slots=True, kw_only=True)
class _Epoch:
    phase: Phase
    truth: _Point
    dt: float
    rate: float
    available: tuple[Phase, ...] | None
    boost: BodyThrust | None = None
    fix: bool = True


def _ascent(t: float) -> _Point:
    # Smooth altitude and a linearly increasing angular rate end on a circle.
    u = t / _BOOST
    r = _R + _ALT * u * u * (3 - 2 * u)
    radial = 6 * _ALT * u * (1 - u) / _BOOST
    omega = _SPIN + (_RATE - _SPIN) * u
    return _polar(r, radial, r * omega, t * (_SPIN + omega) / 2)


def _polar(r: float, radial: float, speed: float, angle: float) -> _Point:
    c, s = cos(angle), sin(angle)
    return _Point(
        position=np.array([r * c, r * s, 0.0]),
        velocity=np.array([radial * c - speed * s, radial * s + speed * c, 0.0]),
        angle=angle,
    )


def _command(t: float, dt: float) -> BodyThrust:
    # Prescribed guidance from the reference curve, independent of filter state.
    mid = t + dt / 2
    u = mid / _BOOST
    r = _R + _ALT * u * u * (3 - 2 * u)
    radial = 6 * _ALT * u * (1 - u) / _BOOST
    omega = _SPIN + (_RATE - _SPIN) * u
    relative = np.array([radial, r * (omega - _SPIN), 0.0])
    acceleration = np.array(
        [
            6 * _ALT * (1 - 2 * u) / _BOOST**2 - r * omega**2 + _MU / r**2,
            r * (_RATE - _SPIN) / _BOOST + 2 * radial * omega,
            0.0,
        ]
    )
    acceleration += (
        _ASCENT.density(r - _R) * 0.00008 * np.linalg.norm(relative) * relative
    )
    return BodyThrust(
        thrust=tuple((2000.0 - mid) * acceleration), mass=2000.0 - t, mass_flow=1.0
    )


class CanopyStress(StrEnum):
    """Truth-only disturbances for the powered flight's parachute descent."""

    NONE = "none"
    WIND = "wind"
    SWING = "swing"
    ASYMMETRIC = "asymmetric"
    COMBINED = "combined"

    def check_duration(self, seconds: float) -> None:
        """Require a finite opening interval for staggered inflation."""
        if not isfinite(seconds) or seconds < 0:
            raise ValueError("invalid inflation duration")
        if self in (self.ASYMMETRIC, self.COMBINED) and seconds == 0:
            raise ValueError(
                "asymmetric deployment requires positive inflation duration"
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class Conditions:
    """Truth-only density, braking force, initial mass and canopy history."""

    density_scale: float = 1.0
    thrust_n: float = 5000.0
    mass_kg: float = 1500.0
    profile: Profile = Profile.STEADY
    orbits: int = 3
    lifting: bool = False
    inflation_s: float = 0.0
    canopy_stress: CanopyStress = CanopyStress.NONE
    canopy_profile: CanopyProfile | None = None

    def __post_init__(self) -> None:
        CanopyStress(self.canopy_stress).check_duration(self.inflation_s)
        if self.orbits not in ORBIT_COUNTS:
            raise ValueError("expected one to three orbits")


def _bank_angle(speed: float) -> float:
    return 1.05 * sin(2 * pi * (7600 - speed) / 3500)


def _lift_ratio(speed: float) -> float:
    fraction = min(1.0, max(0.0, (speed - 800) / 1200))
    return 0.22 * fraction**2 * (3 - 2 * fraction)


def _lift(
    position: np.ndarray, relative: np.ndarray, drag_magnitude: float
) -> np.ndarray:
    """Bank the outward lift direction across the flight path as speed falls."""
    speed = float(np.linalg.norm(relative))
    if speed <= 800:
        return np.zeros(3)
    flow = relative / speed
    up = position - flow * (position @ flow)
    length = float(np.linalg.norm(up))
    if length < 1e-8:
        return np.zeros(3)
    up /= length
    # Synthetic speed guidance. Smoothly unload below 2 km/s.
    ratio = _lift_ratio(speed)
    bank = _bank_angle(speed)
    return drag_magnitude * ratio * (cos(bank) * up + sin(bank) * np.cross(flow, up))


def _return_step(
    point: _Point, dt: float, phase: Phase, t: float, conditions: Conditions
) -> _Point:
    # Independent inertial integration. The body stops turning after orbit.
    def rhs(elapsed: float, y: np.ndarray) -> np.ndarray:
        p, v = y[:3], y[3:]
        r = float(np.linalg.norm(p))
        a = -_MU * p / r**3
        if phase == Phase.RETRO:
            a += (
                np.array([sin(point.angle), -cos(point.angle), 0.0])
                * conditions.thrust_n
                / (conditions.mass_kg - t - elapsed)
            )
        else:
            relative = v - _SPIN * np.array([-p[1], p[0], 0.0])
            drag = (
                CANOPY_DRAG * conditions.profile.multiplier(t, elapsed)
                if phase == Phase.CHUTE
                else 0.002
            )
            if phase == Phase.CHUTE and conditions.inflation_s:
                u = min(1.0, (t + elapsed) / conditions.inflation_s)
                drag = 0.002 + (drag - 0.002) * u * u * (3 - 2 * u)
            load = (
                conditions.density_scale
                * drag
                * _CAPSULE.density(r - _R)
                * np.linalg.norm(relative)
                * relative
            )
            a -= load
            if phase == Phase.ENTRY and conditions.lifting:
                a += _lift(p, relative, float(np.linalg.norm(load)))
        return np.concatenate([v, a])

    solution = solve_ivp(
        rhs,
        (0.0, dt),
        np.concatenate([point.position, point.velocity]),
        method="DOP853",
        rtol=1e-10,
        atol=1e-10,
    )
    if not solution.success:
        raise ArithmeticError(solution.message)
    return _Point(
        position=solution.y[:3, -1], velocity=solution.y[3:, -1], angle=point.angle
    )


def _history(conditions: Conditions = Conditions()) -> Iterator[_Epoch]:
    dt = 2.0
    for i in range(int(_BOOST / dt)):
        t = i * dt
        yield _Epoch(
            phase=Phase.ASCENT,
            truth=_ascent(t + dt),
            dt=dt,
            rate=_SPIN + (_RATE - _SPIN) * (t + dt / 2) / _BOOST,
            boost=_command(t, dt),
            available=(Phase.ASCENT, Phase.COAST),
        )
    point = _ascent(_BOOST)
    for k in range(1, 90 * conditions.orbits + 1):
        point = _polar(_RADIUS, 0.0, _RADIUS * _RATE, _TURN + 2 * pi * k / 90)
        yield _Epoch(
            phase=Phase.COAST,
            truth=point,
            dt=_PERIOD / 90,
            rate=_RATE,
            available=(Phase.COAST,),
            fix=not (80 <= k < 100 or 175 <= k < 188),
        )
    for i in range(36):
        point = _return_step(point, 1.0, Phase.RETRO, i, conditions)
        yield _Epoch(
            phase=Phase.RETRO,
            truth=point,
            dt=1.0,
            rate=0.0,
            available=(Phase.COAST, Phase.RETRO),
        )
    canopy_age = 0.0
    for i in range(4000):
        altitude = hypot(*point.position) - _R
        if altitude <= 0:
            return
        phase = Phase.CHUTE if altitude < 3000 else Phase.ENTRY
        if i < 5:
            dt = 1.0
        elif altitude > 100000:
            dt = 10.0
        elif altitude > 5000:
            dt = 2.0
        else:
            dt = 0.5
        end = _return_step(point, dt, phase, canopy_age, conditions)
        landed = hypot(*end.position) <= _R
        if landed:
            dt = brentq(
                lambda h, point=point, phase=phase, canopy_age=canopy_age: (
                    hypot(
                        *_return_step(point, h, phase, canopy_age, conditions).position
                    )
                    - _R
                ),
                0.0,
                dt,
            )
            end = _return_step(point, dt, phase, canopy_age, conditions)
        yield _Epoch(
            phase=phase,
            truth=end,
            dt=dt,
            rate=0.0,
            available=(Phase.COAST, Phase.RETRO) if i < 5 else None,
        )
        if phase == Phase.CHUTE:
            canopy_age += dt
        if landed:
            return
        point = end
    raise ArithmeticError("return failed to reach sea level")


@dataclass(frozen=True, slots=True, kw_only=True)
class BurnEstimate:
    """Retro mode posterior and marginal standard deviations at cutoff."""

    body_y_newtons: float
    body_y_std_newtons: float
    mass_kg: float
    mass_std_kg: float


@dataclass(frozen=True, slots=True, kw_only=True)
class Score:
    """Pooled posterior position and velocity errors plus final mode probabilities."""

    phase: Phase
    end_seconds: float
    altitude_m: float
    samples: int
    outages: int
    position_rmse_m: float
    velocity_rmse_m_s: float
    probabilities: dict[str, float]
    burn: BurnEstimate | None


_HYPOTHESES = (DragModel.CONSTANT, DragModel.OU, DragModel.ADAPTIVE)


def _phase(mode: Mode) -> Phase:
    return Phase(mode.name.partition("/")[0])


def _coefficient_dynamics(choice: DragModel, center: float) -> PiecewiseOU:
    """Use the same longitudinal prior in both scalar and vector models."""
    adaptive = choice == DragModel.ADAPTIVE
    band = DRAG_BAND * abs(center) if center else 8e-4
    rate = 0.002 if adaptive else 0.2
    diffusion = (
        (0.03 if adaptive else 0.0005) * abs(center)
        if center
        else (1.2e-4 if adaptive else 1e-6)
    )
    return PiecewiseOU(
        lower=center - band,
        upper=center + band,
        equilibrium=center,
        interior_rate=0.0 if adaptive else 1 / 3600,
        lower_rate=rate,
        upper_rate=rate,
        spectral_density=diffusion**2,
    )


def _air_modes(
    phase: Phase, nav: eskf.State, drag: DragModel, density: float
) -> Iterator[Mode]:
    layer = _CAPSULE if phase == Phase.ENTRY else _CANOPY
    nominal = layer.air.coefficient
    assert isinstance(nominal, float)
    enter = (
        None
        if drag == DragModel.FIXED
        else partial(layer.air.initialize, prior=np.array([[(0.05 * nominal) ** 2]]))
    )
    initial = enter(nav) if enter else nav
    grouped = drag == DragModel.IMM
    for choice in _HYPOTHESES if grouped else (drag,):
        models = {}
        if choice in (DragModel.OU, DragModel.ADAPTIVE):
            models["drag"] = _coefficient_dynamics(choice, nominal)
        yield Mode(
            name=f"{phase}/{choice}" if grouped else phase,
            state_group=phase if grouped else None,
            model=TranslationalDynamics(
                forces=[_GRAVITY, layer], substeps=4, parameter_models=models
            ),
            probability=0.0,
            state=initial,
            enter=enter,
            process_noise=WhiteNoise(driver="CWCA", spectral_density=density),
        )


def _vector_modes(nav: eskf.State, density: float) -> Iterator[Mode]:
    # A new VTC hypothesis starts with no lateral preference. Transfers within
    # this family retain all three coefficients and their cross covariance.
    enter = partial(
        _VECTOR.air.initialize, prior=np.diag([(0.05 * _DRAG) ** 2, 5e-4**2, 5e-4**2])
    )
    for choice in _HYPOTHESES:
        models = {}
        if choice != DragModel.CONSTANT:
            models = {
                axis: _coefficient_dynamics(choice, center)
                for axis, center in zip(
                    ("vtc_v", "vtc_t", "vtc_c"), (-_DRAG, 0.0, 0.0), strict=True
                )
            }
        yield Mode(
            name=f"entry/cvac/{choice}",
            state_group="entry/cvac",
            model=TranslationalDynamics(
                forces=[_GRAVITY, _VECTOR], parameter_models=models
            ),
            probability=0.0,
            state=enter(nav),
            enter=enter,
            process_noise=WhiteNoise(driver="CWCA", spectral_density=density),
        )


def _initial(
    *,
    drag: DragModel = DragModel.FIXED,
    entry_models: EntryModels = EntryModels.CSAC,
    air_noise: float = _AIR_NOISE,
    canopy_noise: float | None = None,
    accel_std: float = 0.0,
    gyro_std: float = 0.0,
) -> Bank:
    entry_models = EntryModels(entry_models)
    start = _ascent(0.0)
    nav = eskf.State(
        position=tuple(start.position),
        velocity=tuple(start.velocity),
        attitude=(1.0, 0.0, 0.0, 0.0),
        accel_bias=(0.0, 0.0, 0.0),
        gyro_bias=(0.0, 0.0, 0.0),
        covariance=np.diag(
            [1.0] * 3
            + [0.01] * 3
            + [1e-12] * 3
            + [accel_std**2] * 3
            + [gyro_std**2] * 3
        ),
    )
    coast = TranslationalDynamics(forces=[_GRAVITY])
    retro = TranslationalDynamics(forces=[_GRAVITY, _RETRO])
    burn = partial(_RETRO.initialize, prior=np.diag([25.0**2] * 3 + [10.0**2]))
    modes: list[Mode] = []
    for phase in Phase:
        enter = None
        model = coast
        if phase == Phase.RETRO:
            model = retro
            enter = burn
        elif phase in (Phase.ENTRY, Phase.CHUTE):
            if phase == Phase.CHUTE or entry_models != EntryModels.CVAC:
                density = (
                    canopy_noise
                    if phase == Phase.CHUTE and canopy_noise is not None
                    else air_noise
                )
                modes.extend(_air_modes(phase, nav, drag, density))
            if phase == Phase.ENTRY and entry_models != EntryModels.CSAC:
                modes.extend(_vector_modes(nav, air_noise))
            continue
        modes.append(
            Mode(
                name=phase,
                model=model,
                probability=float(phase == Phase.ASCENT),
                state=enter(nav) if enter else nav,
                enter=enter,
                process_noise=WhiteNoise(
                    driver="CWCA",
                    spectral_density=1e-8 if phase == Phase.COAST else 0.005,
                ),
            )
        )
    return Bank(modes=tuple(modes))


def _eligible(bank: Bank, available: tuple[Phase, ...] | None) -> tuple[Phase, ...]:
    if available is None:
        altitude = hypot(*bank.estimate().position) - _R
        available = (
            (Phase.COAST, Phase.ENTRY)
            if altitude > 5000
            else (Phase.ENTRY, Phase.CHUTE)
        )
    return available


@dataclass(frozen=True, slots=True, kw_only=True)
class FlightRates:
    """Independent phase and within-phase refresh intensities per second."""

    phase: float = 0.02
    drag: float = 0.04

    def __post_init__(self) -> None:
        """Require finite nonnegative intensities."""
        if not all(isfinite(x) and x >= 0 for x in (self.phase, self.drag)):
            raise ValueError("expected finite nonnegative refresh rates")


@dataclass(frozen=True, slots=True, kw_only=True)
class _FlightSwitching(TransitionModel[Mode]):
    available: tuple[Phase, ...]
    rates: FlightRates | None = None

    def __post_init__(self) -> None:
        if not self.available or len(set(self.available)) != len(self.available):
            raise ValueError("expected distinct available phases")

    def matrix(
        self, modes: tuple[Mode, ...], *, dt: float, start: float | None = None
    ) -> np.ndarray:
        available = self.available
        # Allocate mass by phase first. More hypotheses must not buy a phase
        # more prior probability. Inside a phase retain the current hypothesis.
        phases = [_phase(mode) for mode in modes]
        counts = {phase: phases.count(phase) for phase in available}
        matrix = np.zeros((len(phases), len(phases)))
        phase_refresh = 0.02 if self.rates is None else -expm1(-self.rates.phase * dt)
        drag_refresh = 0.02 if self.rates is None else -expm1(-self.rates.drag * dt)
        for i, source in enumerate(phases):
            for j, target in enumerate(phases):
                if target not in available:
                    continue
                count = counts[target]
                if source not in available:
                    matrix[i, j] = 1 / len(available) / count
                    continue
                # A continuous-time phase refresh redraws the drag hypothesis
                # even if it selects the same phase. This gives P(t+s)=P(t)P(s).
                reset = phase_refresh / len(available)
                stay = (1 - phase_refresh) * (source == target)
                within = drag_refresh / count + (1 - drag_refresh) * (i == j)
                if self.rates is None and source == target:
                    matrix[i, j] = (reset + stay) * within
                else:
                    matrix[i, j] = reset / count + stay * within
        return matrix


def _predict(
    bank: Bank,
    *,
    available: tuple[Phase, ...],
    dt: float,
    gyro: ArrayLike,
    gyro_std: float = 0.0,
    gyro_walk_std: float = 0.0,
    accel_walk_std: float = 0.0,
    boost: BodyThrust | None,
    rates: FlightRates | None = None,
) -> Bank:
    modes = []
    for mode in bank.modes:
        if mode.name == Phase.ASCENT and boost is not None:
            mode = replace(
                mode,
                model=TranslationalDynamics(
                    forces=[_GRAVITY, _ASCENT, boost], substeps=2
                ),
            )
        if mode.name == Phase.COAST:
            mode = replace(
                mode,
                model=TranslationalDynamics(forces=[_GRAVITY], substeps=ceil(dt / 10)),
            )
        modes.append(mode)
    return Bank(
        modes=tuple(modes), switching=_FlightSwitching(available=available, rates=rates)
    ).predict(
        dt=dt,
        gyro=gyro,
        gyro_std=gyro_std,
        gyro_walk_std=gyro_walk_std,
        accel_walk_std=accel_walk_std,
    )


def run(*, seed: int = 41, orbits: int = 3) -> list[Score]:
    """Replay noisy fixes through a continuous bank with scheduled mode availability."""
    rng = default_rng(seed)
    bank = _initial()
    scores: list[Score] = []
    seconds = 0.0
    for phase, events in groupby(
        _history(Conditions(orbits=orbits)), key=lambda e: e.phase
    ):
        count = missing = 0
        pos = vel = altitude = 0.0
        for epoch in events:
            seconds += epoch.dt
            bank = _predict(
                bank,
                available=_eligible(bank, epoch.available),
                dt=epoch.dt,
                gyro=(0.0, 0.0, epoch.rate),
                boost=epoch.boost,
            )
            truth = epoch.truth
            altitude = hypot(*truth.position) - _R
            if epoch.fix:
                bank = bank.observe_position(
                    truth.position + rng.normal(0.0, 3.0, 3), std=3.0
                )
                bank = bank.observe_velocity(
                    truth.velocity + rng.normal(0.0, 0.15, 3), std=0.15
                )
            else:
                missing += 1
            state = bank.estimate()
            count += 1
            pos += float(np.linalg.norm(truth.position - state.position) ** 2)
            vel += float(np.linalg.norm(truth.velocity - state.velocity) ** 2)
        burn = None
        if phase == Phase.RETRO:
            state = next(m.state for m in bank.modes if m.name == Phase.RETRO)
            indices = {
                name: i
                for i, name in enumerate(
                    state.parameters, state.dimension - len(state.parameters)
                )
            }
            variances = state.covariance.diagonal()
            burn = BurnEstimate(
                body_y_newtons=state.parameters["thrust_y"],
                body_y_std_newtons=sqrt(variances[indices["thrust_y"]]),
                mass_kg=state.parameters["mass_kg"],
                mass_std_kg=sqrt(variances[indices["mass_kg"]]),
            )
        scores.append(
            Score(
                phase=phase,
                burn=burn,
                end_seconds=seconds,
                altitude_m=altitude,
                samples=count,
                outages=missing,
                position_rmse_m=sqrt(pos / count),
                velocity_rmse_m_s=sqrt(vel / count),
                probabilities={m.name: m.probability for m in bank.modes},
            )
        )
    return scores


def _main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--orbits", type=int, choices=ORBIT_COUNTS, default=3)
    args = parser.parse_args()
    print(
        dumps(
            [asdict(row) for row in run(seed=args.seed, orbits=args.orbits)],
            allow_nan=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    _main()
