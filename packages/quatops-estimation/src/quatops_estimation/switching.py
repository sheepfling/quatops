"""Discrete and continuous switching policies shared by both IMM banks."""

from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from math import isfinite, ulp

import numpy as np

__all__ = [
    "ContinuousTimeMarkov",
    "FixedTransition",
    "ModeWeight",
    "ScheduledTransition",
    "Stage",
    "TransitionModel",
    "TransitionReport",
    "grouped_transition",
    "validate_transition",
]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ModeWeight:
    """Named hypothesis and probability at an instant."""

    name: str
    probability: float

    def __post_init__(self) -> None:
        """Require a name and finite probability."""
        if not self.name.strip() or not 0 <= self.probability <= 1:
            raise ValueError("expected a mode name and probability in [0, 1]")


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class TransitionReport:
    """Prediction diagnostics in bank order, with sources along rows.

    Row sums of mass are prior probabilities and column sums are predicted
    probabilities before correction. Both arrays are read-only snapshots.
    """

    names: tuple[str, ...]
    matrix: np.ndarray
    mass: np.ndarray


class TransitionModel[M: ModeWeight](ABC):
    """Return interval probabilities from the current modes in bank order."""

    __slots__ = ()

    @abstractmethod
    def matrix(
        self, modes: tuple[M, ...], *, dt: float, start: float | None = None
    ) -> np.ndarray:
        """Return P(destination | source) for dt seconds beginning at start."""


def validate_transition(matrix: np.ndarray, n: int) -> None:
    """Require an n-by-n row-stochastic probability matrix."""
    if (
        matrix.shape != (n, n)
        or matrix.dtype.kind not in "iuf"
        or np.any(matrix < 0)
        or not np.allclose(matrix.sum(axis=1), 1, atol=1e-12, rtol=0)
    ):
        raise ValueError("expected a nonnegative row-stochastic transition matrix")


def grouped_transition(
    groups: Sequence[str],
    *,
    group_probability: float,
    within_probability: float,
    available: Collection[str] | None = None,
    redraw_on_return: bool = True,
) -> np.ndarray:
    """Build a row-stochastic transition with equal mass per eligible group.

    Supply one group label per mode in bank order. On a group refresh,
    draw uniformly among available groups and then their members. Otherwise
    retain the current mode or redraw within its group. Sources leaving
    eligibility always refresh. Set redraw_on_return=False to apply the
    within-group rule even when a refresh reselects the current group.

    Both probabilities apply to one interval. For independent continuous
    refresh rates use -expm1(-rate * dt) and keep redraw_on_return=True.
    """
    if not (0 <= group_probability <= 1 and 0 <= within_probability <= 1):
        raise ValueError("expected refresh probabilities in [0, 1]")
    if isinstance(groups, str) or not groups or any(not g.strip() for g in groups):
        raise ValueError("expected a group name per mode")
    counts = Counter(groups)
    active = set(counts) if available is None else set(available)
    if (
        not active
        or not active.issubset(counts)
        or isinstance(available, str)
        or (available is not None and len(active) != len(available))
    ):
        raise ValueError("expected distinct available groups present in the bank")
    matrix = np.zeros((len(groups), len(groups)))
    reset = group_probability / len(active)
    for i, source in enumerate(groups):
        for j, target in enumerate(groups):
            if target not in active:
                continue
            count = counts[target]
            if source not in active:
                matrix[i, j] = 1 / len(active) / count
                continue
            stay = (1 - group_probability) * (source == target)
            within = within_probability / count + (1 - within_probability) * (i == j)
            if not redraw_on_return and source == target:
                matrix[i, j] = (reset + stay) * within
            else:
                matrix[i, j] = reset / count + stay * within
    return matrix


def _snapshot(names: tuple[str, ...], values: np.ndarray) -> np.ndarray:
    if not names or any(not n.strip() for n in names) or len(set(names)) != len(names):
        raise ValueError("expected unique nonempty mode names")
    if (
        values.shape != (len(names), len(names))
        or values.dtype.kind not in "iuf"
        or not np.isfinite(values).all()
    ):
        raise ValueError("expected a finite square matrix matching mode names")
    return np.frombuffer(
        values.astype(float, copy=False).tobytes(), dtype=float
    ).reshape(values.shape)


def _ordered(
    names: tuple[str, ...], modes: tuple[ModeWeight, ...], data: np.ndarray
) -> np.ndarray:
    order = tuple(m.name for m in modes)
    if names == order:
        return data
    if set(order) != set(names):
        raise ValueError("switching names must match bank modes")
    indices = [names.index(name) for name in order]
    return data[np.ix_(indices, indices)]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class FixedTransition(TransitionModel[ModeWeight]):
    """Apply the same named discrete matrix per prediction regardless of dt."""

    names: tuple[str, ...]
    probabilities: np.ndarray

    def __post_init__(self) -> None:
        """Snapshot the named row-stochastic matrix."""
        object.__setattr__(self, "names", tuple(self.names))
        data = _snapshot(self.names, self.probabilities)
        validate_transition(data, len(self.names))
        object.__setattr__(self, "probabilities", data)

    def matrix(
        self, modes: tuple[ModeWeight, ...], *, dt: float, start: float | None = None
    ) -> np.ndarray:
        """Align both axes with the caller's mode order."""
        return _ordered(self.names, modes, self.probabilities)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class ContinuousTimeMarkov(TransitionModel[ModeWeight]):
    """Exponentiate a named row generator in inverse seconds for each interval."""

    names: tuple[str, ...]
    generator: np.ndarray

    def __post_init__(self) -> None:
        """Require nonnegative off-diagonal rates and zero row sums."""
        object.__setattr__(self, "names", tuple(self.names))
        q = _snapshot(self.names, self.generator)
        rates = q.copy()
        np.fill_diagonal(rates, 0.0)
        if (
            np.any(rates < 0)
            or np.any(q.diagonal() > 0)
            or not np.allclose(-q.diagonal(), rates.sum(axis=1), rtol=1e-12, atol=0.0)
        ):
            raise ValueError("expected a Markov generator with zero row sums")
        object.__setattr__(self, "generator", q)

    def matrix(
        self, modes: tuple[ModeWeight, ...], *, dt: float, start: float | None = None
    ) -> np.ndarray:
        """Return exp(dt Q), including possible multiple jumps within an interval."""
        from scipy.linalg import expm  # noqa: PLC0415 - optional switching extra

        if not isfinite(dt) or dt <= 0:
            raise ValueError("expected positive finite dt")
        q = _ordered(self.names, modes, self.generator)
        return np.asarray(expm(dt * q))


@dataclass(frozen=True, slots=True, kw_only=True)
class Stage[M: ModeWeight]:
    """A policy effective from an inclusive start time in seconds."""

    start: float
    model: TransitionModel[M]

    def __post_init__(self) -> None:
        """Require a finite event time."""
        if not isfinite(self.start):
            raise ValueError("expected finite stage start")


@dataclass(frozen=True, slots=True, kw_only=True)
class ScheduledTransition[M: ModeWeight](TransitionModel[M]):
    """Select a policy at an explicit time. Split predictions at stage boundaries."""

    stages: tuple[Stage[M], ...]

    def __post_init__(self) -> None:
        """Require a nonempty, strictly increasing schedule."""
        object.__setattr__(self, "stages", tuple(self.stages))
        if not self.stages or any(
            a.start >= b.start for a, b in zip(self.stages, self.stages[1:])
        ):
            raise ValueError("expected strictly increasing stages")

    def matrix(
        self, modes: tuple[M, ...], *, dt: float, start: float | None = None
    ) -> np.ndarray:
        """Reject missing times, uncovered intervals and steps spanning events."""
        if start is None or not isfinite(start) or start < self.stages[0].start:
            raise ValueError("expected start covered by the schedule")
        if not isfinite(dt) or dt <= 0:
            raise ValueError("expected positive finite dt")
        current = self.stages[0]
        for stage in self.stages[1:]:
            if stage.start > start:
                # Allow one rounding unit for decimal timestamps such as 0.1 + 0.2.
                if start + dt - stage.start > ulp(stage.start):
                    raise ValueError("split prediction at the next stage boundary")
                break
            current = stage
        return current.model.matrix(modes, dt=dt, start=start)
