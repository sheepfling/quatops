"""Horizontal wind and transverse oscillator dynamics for the flight IMM."""

from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from functools import partial
from math import cos, exp, pi, sin

import numpy as np

from qualification import friendship as flight
from quatops.python import hamilton
from quatops_estimation import eskf
from quatops_estimation.forces import Force, ForceEvaluation, TranslationalDynamics
from quatops_estimation.imm import Mode

WIND = ("wind_e", "wind_n")
TREND = ("wind_rate_e", "wind_rate_n")
SWING = ("accel_e", "accel_n", "jerk_e", "jerk_n")


_AXIS = np.asarray(hamilton.skew_matrix((0.0, 0.0, 1.0)))
_SPIN = flight._SPIN * _AXIS


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class _Horizontal:
    basis: np.ndarray
    east_gradient: np.ndarray
    north_gradient: np.ndarray


def _horizontal(state: eskf.Nominal) -> _Horizontal:
    p = np.asarray(state.position)
    r = np.linalg.norm(p)
    east = _AXIS @ p
    radius = np.linalg.norm(east)
    if radius < 1e-6:
        raise ValueError("horizontal canopy frame undefined at the poles")
    up = p / r
    east /= radius
    de = (np.eye(3) - np.outer(east, east)) @ _AXIS / radius
    du = (np.eye(3) - np.outer(up, up)) / r
    dn = hamilton.skew_matrix(up) @ de - hamilton.skew_matrix(east) @ du
    return _Horizontal(
        basis=np.column_stack((east, np.cross(up, east))),
        east_gradient=de,
        north_gradient=dn,
    )


def _oscillator(t: float) -> np.ndarray:
    """Exact damped acceleration/jerk transition on two horizontal axes."""
    w = 2 * pi / 5.5
    decay = 0.08
    c, s = cos(w * t), sin(w * t) / w
    return exp(-decay * t) * np.kron(
        [[c + decay * s, s], [-(w * w + decay**2) * s, c - decay * s]], np.eye(2)
    )


class CanopyLoad(Force):
    """CSAC relative to moving air plus optional flow-normal acceleration."""

    def dependencies(self, state: eskf.Nominal) -> tuple[int, ...]:
        return (*range(6), *range(15, state.dimension))

    def evaluate(self, state: eskf.Nominal, elapsed: float) -> ForceEvaluation:
        frame = _horizontal(state)
        basis, de, dn = frame.basis, frame.east_gradient, frame.north_gradient
        wind = np.array([state.parameters[k] for k in WIND])
        if TREND[0] in state.parameters:
            wind += elapsed * np.array([state.parameters[k] for k in TREND])
        velocity = np.asarray(state.velocity) - basis @ wind
        drag = flight._CANOPY.evaluate(
            replace(state, velocity=tuple(velocity)), elapsed
        )
        dw = np.zeros((3, state.dimension))
        dw[:, :3] = de * wind[0] + dn * wind[1]
        dw[:, 16:18] = basis
        if TREND[0] in state.parameters:
            dw[:, 18:20] = elapsed * basis
        jac = drag.jacobian - drag.jacobian[:, 3:6] @ dw
        if SWING[0] not in state.parameters:
            return ForceEvaluation(acceleration=drag.acceleration, jacobian=jac)

        # Integrate the oscillator exactly at each RK stage. Its initial
        # state remains the differentiation coordinate throughout the step.
        transition = _oscillator(elapsed)[:2]
        a = transition @ [state.parameters[k] for k in SWING]
        side = basis @ a
        ds = np.zeros_like(dw)
        ds[:, :3] = de * a[0] + dn * a[1]
        ds[:, 20:] = basis @ transition
        relative = velocity - _SPIN @ state.position
        speed = np.linalg.norm(relative)
        if speed < 1e-8:
            return ForceEvaluation(acceleration=drag.acceleration, jacobian=jac)
        u = relative / speed
        normal = np.eye(3) - np.outer(u, u)
        dv = -dw
        dv[:, :3] -= _SPIN
        dv[:, 3:6] += np.eye(3)
        jac += (
            normal @ ds
            - ((side @ u) * np.eye(3) + np.outer(u, side)) @ normal @ dv / speed
        )
        return ForceEvaluation(
            acceleration=drag.acceleration + normal @ side, jacobian=jac
        )


LOAD = CanopyLoad()


class CanopyDynamics(TranslationalDynamics):
    """Propagate local wind and optional damped transverse motion."""

    @staticmethod
    def enter(nav: eskf.State, *, swing: bool) -> eskf.State:
        # At terminal descent the horizontal ground velocity approximates
        # the wind. The independent prior describes slip relative to it.
        frame = _horizontal(nav)
        relative = nav.velocity - _SPIN @ nav.position
        drift = frame.basis.T @ relative
        means = {
            "drag": flight.CANOPY_DRAG,
            **dict(zip(WIND, drift, strict=True)),
            **dict.fromkeys(TREND, 0.0),
        }
        std = [0.05 * flight.CANOPY_DRAG, 1.5, 1.5, 0.5, 0.5]
        if swing:
            means.update(dict.fromkeys(SWING, 0.0))
            std.extend([1.0, 1.0, 1.0, 1.0])
        state = nav.with_parameters(means, prior=np.diag(np.square(std)))
        # Include the navigation uncertainty once, with its cross terms.
        transform = np.eye(state.dimension)
        transform[16:18, :3] = (
            np.vstack((relative @ frame.east_gradient, relative @ frame.north_gradient))
            - frame.basis.T @ _SPIN
        )
        transform[16:18, 3:6] = frame.basis.T
        return replace(state, covariance=transform @ state.covariance @ transform.T)

    def __call__(self, state: eskf.Nominal, dt: float) -> eskf.TranslationStep:
        step = super().__call__(state, dt)
        params = dict(step.parameters)
        jac = step.jacobian.copy()
        for wind, rate in zip(WIND, TREND, strict=True):
            params[wind] += dt * params[rate]
        jac[7:9, 18:20] = dt * np.eye(2)
        std = [0.025, 0.025, 0.08, 0.08]
        if SWING[0] in params:
            transition = _oscillator(dt)
            endpoint = transition @ [params[k] for k in SWING]
            params.update(zip(SWING, endpoint, strict=True))
            jac[-4:, -4:] = transition
            std.extend([0.02, 0.02, 0.12, 0.12])
        # Independent interval innovations perturb the whole trajectory,
        # including the position/velocity cross covariance with each state.
        influence = jac[:, 16:] * std
        return replace(
            step, parameters=params, jacobian=jac, noise=dt * influence @ influence.T
        )


def opening(nav: eskf.State) -> eskf.State:
    """Start with capsule drag and allow rapid lateral changes during opening."""
    return nav.with_parameters(
        {"drag": flight._DRAG, **dict.fromkeys(WIND, 0.0)},
        prior=np.diag(np.square([0.0005, 2.0, 2.0])),
    )


def competitors(scalar: Mode, nav: eskf.State) -> Iterator[Mode]:
    """Retain the scalar prior and give each augmented layout independent entry."""
    assert scalar.enter is not None
    yield replace(scalar, name="chute/scalar", state=scalar.enter(nav))
    for name in ("wind", "oscillating"):
        enter = partial(CanopyDynamics.enter, swing=name == "oscillating")
        yield replace(
            scalar,
            name=f"chute/{name}",
            model=CanopyDynamics(forces=[flight._GRAVITY, LOAD], substeps=4),
            state_group=None,
            state=enter(nav),
            enter=enter,
        )


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class _Motion:
    seconds: float
    lateral: np.ndarray
    rate: np.ndarray


@dataclass(slots=True, eq=False)
class SwingEvidence:
    """Check sustained alignment of lateral loading and angular acceleration."""

    _history: deque[_Motion] = field(default_factory=deque, init=False)
    _time: float = field(default=0.0, init=False)
    support_s: float = field(default=0.0, init=False)

    def observe(self, *, dt: float, lateral: np.ndarray, rate: np.ndarray) -> None:
        self._time += dt
        self._history.append(
            _Motion(seconds=self._time - dt / 2, lateral=lateral, rate=rate)
        )
        # Start scoring after six seconds, then retain a full cycle down
        # to 0.08 Hz to avoid discarding the slower reversals.
        while (
            len(self._history) > 2
            and self._history[1].seconds <= self._history[-1].seconds - 12.5
        ):
            self._history.popleft()
        self.support_s = self.support_s + dt if self.supported() else 0.0

    def supported(self) -> bool:
        if (
            len(self._history) < 7
            or self._history[-1].seconds - self._history[0].seconds < 6
        ):
            return False
        dt = np.diff([r.seconds for r in self._history])
        rate = np.array([r.rate for r in self._history])
        lateral = np.array([r.lateral for r in self._history])
        # Both signals refer to the midpoint between adjacent IMU blocks.
        x = (lateral[1:] + lateral[:-1]) / 2
        y = np.diff(rate, axis=0) / dt[:, None]
        # A pulse or a sustained turn must not masquerade as a reversal.
        power = np.average(np.sum(y * y, axis=1), weights=dt)
        if (
            power < 0.002**2
            or np.linalg.norm(np.average(y, axis=0, weights=dt)) ** 2 > 0.3 * power
        ):
            return False
        if np.max(np.sum(y * y, axis=1)) > 5 * power:
            return False
        x -= np.average(x, axis=0, weights=dt)
        y -= np.average(y, axis=0, weights=dt)
        xx = np.average(np.sum(x * x, axis=1), weights=dt)
        yy = np.average(np.sum(y * y, axis=1), weights=dt)
        xy = np.average(np.sum(x * y, axis=1), weights=dt)
        return bool(xx > 0.04**2 and xy > 0.55 * np.sqrt(xx * yy))


@dataclass(frozen=True, slots=True, kw_only=True)
class CanopySwitching(flight._FlightSwitching):
    """Retain opening under load and release unsupported lateral states."""

    support_s: float = 0.0

    def matrix(
        self, modes: tuple[Mode, ...], *, dt: float, start: float | None = None
    ) -> np.ndarray:
        matrix = flight._FlightSwitching.matrix(self, modes, dt=dt, start=start)
        if flight.Phase.CHUTE not in self.available or dt == 0:
            return matrix
        indices = {mode.name: i for i, mode in enumerate(modes)}
        opening_index = indices.get("chute/inflating")
        if opening_index is not None:
            inflating = modes[opening_index]
            if inflating.probability > 0.5:
                state = inflating.state
                acceleration = (
                    LOAD.evaluate(state, 0).acceleration
                    + flight._GRAVITY.evaluate(state, 0).acceleration
                )
                up = np.asarray(state.position) / np.linalg.norm(state.position)
                if acceleration @ up > 0.8:
                    # A canopy still braking rapidly has not established
                    # terminal descent. Keep the phase prior unchanged.
                    for name in ("chute/scalar", "chute/wind", "chute/oscillating"):
                        col = indices[name]
                        matrix[:, opening_index] += matrix[:, col]
                        matrix[:, col] = 0
                    return matrix
        if self.support_s > 0:
            # Repeated agreement must overcome the diffuse prior on a newly
            # entering oscillator. Ramp up over four seconds of uninterrupted
            # support. Redistribute only the two simpler canopy columns.
            hazard = min(24.0, 6.0 * self.support_s)
            for name in ("chute/scalar", "chute/wind"):
                i = indices[name]
                release = matrix[:, i] * (1 - exp(-hazard * dt))
                matrix[:, i] -= release
                matrix[:, indices["chute/oscillating"]] += release
            return matrix
        for source, target in (
            ("chute/oscillating", "chute/wind"),
            ("chute/wind", "chute/scalar"),
        ):
            i = indices[source]
            mode = modes[i]
            if not mode.probability:
                continue
            # The last four states are the extra coordinates relative to
            # the nested model. Use their full joint marginal, including rates.
            state = mode.state
            feature = np.array(list(state.parameters.values())[-4:])
            covariance = state.covariance[-4:, -4:]
            distance = float(feature @ np.linalg.solve(covariance, feature))
            release = matrix[i, i] * (1 - exp(-dt * 4 * exp(-distance / 2)))
            matrix[i, i] -= release
            matrix[i, indices[target]] += release
        return matrix
