"""Interacting multiple models for local-error Hamilton navigation estimates."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from math import isfinite, log, pi
from typing import Self

import numpy as np
from numpy.typing import ArrayLike

from quatops.python import hamilton

from . import eskf
from ._filter import components, vector
from .process_noise import ProcessNoise

__all__ = ["Bank", "Mode"]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Mode:
    """One hypothesis and its transition entry rule.

    On a switch, enter receives the incoming 15-state navigation marginal
    and supplies the destination's additional states and prior. Omit it for
    unaugmented models. Self transitions retain the entire joint estimate.
    """

    name: str
    model: eskf.TranslationModel
    state: eskf.State
    probability: float
    enter: Callable[[eskf.State], eskf.State] | None = None
    process_noise: ProcessNoise | None = None

    def __post_init__(self) -> None:
        """Require an identified hypothesis with a valid probability."""
        if not self.name.strip() or not 0 <= self.probability <= 1:
            raise ValueError("expected a mode name and probability in [0, 1]")
        if self.enter is None and len(self.state.covariance) != 15:
            raise ValueError("augmented modes require an entry rule")


def _coordinates(state: eskf.State, offset: np.ndarray) -> np.ndarray:
    return np.concatenate(
        [
            state.position,
            state.velocity,
            offset,
            state.accel_bias,
            state.gyro_bias,
            state.residual_acceleration or (),
            list(state.parameters.values()),
        ]
    )


def _mix(states: Sequence[eskf.State], weights: np.ndarray) -> eskf.State:
    base = states[int(np.argmax(weights))]
    if len(states) == 1:
        return base
    q = base.attitude
    # Intrinsic local mean, with the largest component as the initial chart.
    for _ in range(24):
        offsets = np.array(
            [hamilton.boxminus(s.attitude, q, frame="body") for s in states]
        )
        if np.any(np.linalg.norm(offsets, axis=1) >= pi - 1e-10):
            raise ValueError("ambiguous attitude mixture at the rotation cut locus")
        delta = weights @ offsets
        if np.linalg.norm(delta) < 1e-12:
            break
        q = hamilton.boxplus(q, delta, frame="body")
    else:
        raise ValueError("attitude mixture failed to converge")
    coords = np.array(
        [_coordinates(s, d) for s, d in zip(states, offsets, strict=True)]
    )
    mean = weights @ coords
    p = np.zeros_like(base.covariance)
    for s, w, x in zip(states, weights, coords, strict=True):
        # d Log(Exp(offset) Exp(error)) / d error in the mean tangent.
        transport = np.eye(len(p))
        transport[6:9, 6:9] = hamilton.so3_right_jacobian_inverse(x[6:9])
        p += w * (transport @ s.covariance @ transport.T + np.outer(x - mean, x - mean))
    return eskf.State(
        position=components(mean[:3]),
        velocity=components(mean[3:6]),
        attitude=q,
        accel_bias=components(mean[9:12]),
        gyro_bias=components(mean[12:15]),
        residual_acceleration=components(mean[15:18])
        if base.residual_acceleration is not None
        else None,
        parameters={
            key: float(mean[i])
            for i, key in enumerate(
                base.parameters, start=len(p) - len(base.parameters)
            )
        },
        covariance=0.5 * (p + p.T),
    )


def _incoming(destination: Mode, source: Mode) -> eskf.State:
    if destination is source:
        return source.state
    nav = source.state.without_parameters(drop_acceleration=True)
    state = nav if destination.enter is None else destination.enter(nav)
    target = destination.state
    if tuple(state.parameters) != tuple(target.parameters) or (
        state.residual_acceleration is None
    ) != (target.residual_acceleration is None):
        raise ValueError("entry rule changed destination state layout")
    return state


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Bank:
    """Ordered IMM hypotheses. All operations return new snapshots."""

    modes: tuple[Mode, ...]

    def __post_init__(self) -> None:
        """Require unique names and normalized probabilities."""
        modes = tuple(self.modes)
        if len({m.name for m in modes}) != len(modes):
            raise ValueError("mode names must be unique")
        if abs(sum(m.probability for m in modes) - 1) > 1e-12:
            raise ValueError("mode probabilities must sum to one")
        object.__setattr__(self, "modes", modes)

    def estimate(self) -> eskf.State:
        """Fuse the 15 shared errors including between-mode uncertainty."""
        active = [m for m in self.modes if m.probability > 0]
        return _mix(
            [m.state.without_parameters(drop_acceleration=True) for m in active],
            np.array([m.probability for m in active]),
        )

    def predict(
        self,
        *,
        transition: ArrayLike,
        gyro: ArrayLike,
        dt: float,
        gyro_std: float,
        gyro_walk_std: float,
        accel_walk_std: float,
    ) -> Self:
        """Mix and predict once. Each transition row gives P(destination | source).

        The matrix applies to this interval. Supply identity to propagate
        without switching. Gyro and bias noise units follow eskf.predict_motion.
        """
        matrix = np.asarray(transition)
        n = len(self.modes)
        if (
            matrix.shape != (n, n)
            or matrix.dtype.kind not in "iuf"
            or np.any(matrix < 0)
            or not np.allclose(matrix.sum(axis=1), 1, atol=1e-12, rtol=0)
        ):
            raise ValueError("expected a nonnegative row-stochastic transition matrix")
        mass = matrix * np.array([m.probability for m in self.modes])[:, None]
        modes: list[Mode] = []
        for destination, column in zip(self.modes, mass.T, strict=True):
            total = float(column.sum())
            if not total:
                modes.append(replace(destination, probability=0.0))
                continue
            states = [
                _incoming(destination, source)
                for source, w in zip(self.modes, column, strict=True)
                if w > 0
            ]
            mixed = _mix(states, column[column > 0] / total)
            predicted = eskf.predict_motion(
                mixed,
                model=destination.model,
                process_noise=destination.process_noise,
                gyro=gyro,
                dt=dt,
                gyro_std=gyro_std,
                gyro_walk_std=gyro_walk_std,
                accel_walk_std=accel_walk_std,
            )
            modes.append(replace(destination, state=predicted, probability=total))
        return replace(self, modes=tuple(modes))

    def observe_velocity(self, measured: ArrayLike, *, std: float) -> Self:
        """Update probabilities and estimates from world velocity in m/s."""
        return self._observe(vector(measured), std, velocity=True)

    def observe_position(self, measured: ArrayLike, *, std: float) -> Self:
        """Update probabilities and estimates from world position in meters."""
        return self._observe(vector(measured), std, velocity=False)

    def _observe(self, measurement: np.ndarray, std: float, *, velocity: bool) -> Self:
        if not isfinite(std) or std <= 0:
            raise ValueError("expected a finite positive measurement std")
        block = slice(3, 6) if velocity else slice(0, 3)
        observe = eskf.observe_velocity if velocity else eskf.observe_position
        logs = np.full(len(self.modes), -np.inf)
        updated: list[Mode] = []
        for i, m in enumerate(self.modes):
            if not m.probability:
                updated.append(m)
                continue
            state = m.state
            innovation = measurement - (state.velocity if velocity else state.position)
            chol = np.linalg.cholesky(
                state.covariance[block, block] + std**2 * np.eye(3)
            )
            z = np.linalg.solve(chol, innovation)
            logs[i] = log(m.probability) - np.log(np.diag(chol)).sum() - 0.5 * (z @ z)
            updated.append(replace(m, state=observe(state, measurement, std=std)))
        weights = np.exp(logs - logs.max())
        weights /= weights.sum()
        return replace(
            self,
            modes=tuple(
                replace(m, probability=float(w))
                for m, w in zip(updated, weights, strict=True)
            ),
        )
