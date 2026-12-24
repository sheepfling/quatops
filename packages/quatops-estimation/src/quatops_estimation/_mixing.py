"""Shared IMM probability and local covariance operations."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from math import log, sqrt

import numpy as np
from numpy.typing import ArrayLike

from ._sigma import qr_root
from .inference import Estimate, Update


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Weighted:
    name: str
    probability: float

    def __post_init__(self) -> None:
        """Require a name and finite probability."""
        if not self.name.strip() or not 0 <= self.probability <= 1:
            raise ValueError("expected a mode name and probability in [0, 1]")


def validate(modes: Sequence[Weighted]) -> None:
    if len({m.name for m in modes}) != len(modes):
        raise ValueError("mode names must be unique")
    if abs(sum(m.probability for m in modes) - 1) > 1e-12:
        raise ValueError("mode probabilities must sum to one")


def transition_mass(probabilities: np.ndarray, transition: ArrayLike) -> np.ndarray:
    matrix = np.asarray(transition)
    n = len(probabilities)
    if (
        matrix.shape != (n, n)
        or matrix.dtype.kind not in "iuf"
        or np.any(matrix < 0)
        or not np.allclose(matrix.sum(axis=1), 1, atol=1e-12, rtol=0)
    ):
        raise ValueError("expected a nonnegative row-stochastic transition matrix")
    return matrix * probabilities[:, None]


def compatible[T](expected: Estimate[T], actual: Estimate[T]) -> None:
    if (
        type(expected.space) is not type(actual.space)
        or expected.factor.shape != actual.factor.shape
    ):
        raise ValueError("mapped estimate has incompatible space or dimension")


def mix[T](states: Sequence[Estimate[T]], weights: np.ndarray) -> Estimate[T]:
    base = states[int(np.argmax(weights))]
    if len(states) == 1:
        return base
    for state in states:
        compatible(base, state)
    space = base.space
    center = space.mean([s.point for s in states], weights, lambda: base.point)
    columns: list[np.ndarray] = []
    for state, w in zip(states, weights, strict=True):
        offset = space.minus(state.point, center)
        # Reset maps perturbations from the center chart into the component
        # chart. Solve in the reverse direction to mix in the center chart.
        within = np.linalg.solve(space.reset(center, offset), state.factor)
        columns.append(sqrt(w) * np.column_stack([within, offset]))
    return Estimate(space=space, point=center, factor=qr_root(np.hstack(columns)))


def reweight[M: Weighted](
    modes: tuple[M, ...],
    condition: Callable[[M], Update[M]],
    on_mode: Callable[[Update[M]], None] | None,
) -> tuple[M, ...] | None:
    logs = np.full(len(modes), -np.inf)
    updated = list(modes)
    dimension = None
    for i, mode in enumerate(modes):
        if not mode.probability:
            continue
        result = condition(mode)
        if dimension is not None and len(result.innovation) != dimension:
            raise ValueError("inconsistent measurement dimensions")
        dimension = len(result.innovation)
        if on_mode is not None:
            on_mode(result)
        if result.accepted:
            logs[i] = log(mode.probability) + result.log_likelihood
            updated[i] = result.state
    if np.all(np.isneginf(logs)):
        return None
    weights = np.exp(logs - logs.max())
    weights /= weights.sum()
    return tuple(
        replace(m, probability=float(w)) for m, w in zip(updated, weights, strict=True)
    )
