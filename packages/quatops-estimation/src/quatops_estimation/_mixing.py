"""Shared IMM probability and local covariance operations."""

from collections.abc import Callable, Sequence
from dataclasses import replace
from math import isfinite, log, sqrt, ulp

import numpy as np
from numpy.typing import ArrayLike

from ._sigma import qr_root
from .inference import Estimate, Update
from .switching import (
    FixedTransition,
    ModeWeight,
    TransitionModel,
    TransitionReport,
    validate_transition,
)


def validate(modes: Sequence[ModeWeight]) -> None:
    if len({m.name for m in modes}) != len(modes):
        raise ValueError("mode names must be unique")
    if abs(sum(m.probability for m in modes) - 1) > 1e-12:
        raise ValueError("mode probabilities must sum to one")


def transition_mass[M: ModeWeight](
    modes: tuple[M, ...],
    transition: ArrayLike | None,
    switching: TransitionModel[M] | None,
    *,
    dt: float,
    start: float | None,
    on_transition: Callable[[TransitionReport], None] | None,
) -> np.ndarray:
    if not isfinite(dt) or dt <= 0:
        raise ValueError("expected positive finite dt")
    if transition is not None:
        matrix = np.asarray(transition)
    elif switching is not None:
        matrix = switching.matrix(modes, dt=dt, start=start)
    else:
        raise ValueError("provide transition or configure switching on the bank")
    if transition is not None or type(switching) is not FixedTransition:
        validate_transition(matrix, len(modes))
    mass = matrix * np.array([m.probability for m in modes], dtype=float)[:, None]
    # Long gaps between observations can accumulate roundoff. Avoid
    # rescaling valid mixtures for ordinary summation error (one ulp per
    # source), which perturbs the relative weights of large world positions.
    total = float(mass.sum())
    if abs(total - 1.0) > len(modes) * ulp(1.0):
        mass /= total
    if on_transition is not None:
        probabilities = matrix.copy()
        probabilities.flags.writeable = False
        joint = mass.copy()
        joint.flags.writeable = False
        on_transition(
            TransitionReport(
                names=tuple(m.name for m in modes), matrix=probabilities, mass=joint
            )
        )
    return mass


def destination_probability(total: float) -> float:
    # Summing a normalized column can round above one when all sources
    # switch to a single destination. Keep input validation strict.
    return 1.0 if 1.0 < total <= 1.0 + 1e-12 else total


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


def reweight[M: ModeWeight](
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
