"""Interacting multiple models with a caller-defined common state space."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from math import isfinite
from typing import Self, get_args

import numpy as np
from numpy.typing import ArrayLike

from ._mixing import (
    compatible,
    destination_probability,
    mix,
    reweight,
    transition_mass,
    validate,
)
from ._sigma import Algorithm
from .inference import (
    Estimate,
    Noise,
    Observation,
    ProcessModel,
    Rule,
    Update,
    predict,
    update,
)
from .switching import ModeWeight, TransitionModel, TransitionReport

__all__ = ["Bank", "Hypothesis", "Incoming", "Mode", "shared_mode"]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Incoming[C]:
    """A cross-mode estimate in common coordinates and its joint transition mass."""

    estimate: Estimate[C]
    mass: float

    def __post_init__(self) -> None:
        """Only positive contributions enter a destination."""
        if not isfinite(self.mass) or self.mass <= 0:
            raise ValueError("expected positive finite transition mass")


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Hypothesis[C, U, Z](ModeWeight, ABC):
    """Shared interface for modes with different private point types.

    C is the common point type, U the control, and Z the sensor data.
    Each mode interprets the same control and observation in its own state.
    """

    @abstractmethod
    def common(self) -> Estimate[C]:
        """Project into the common space, including covariance."""

    @abstractmethod
    def advance(
        self,
        *,
        retained: float,
        incoming: Sequence[Incoming[C]],
        control: U,
        dt: float,
    ) -> Self:
        """Mix incoming joint probability masses and predict one interval."""

    @abstractmethod
    def condition(
        self, data: Z, algorithm: Rule, max_nis: float | None
    ) -> Update[Self]:
        """Return the corrected hypothesis and predictive observation diagnostics."""


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Mode[T, C, U, Z](Hypothesis[C, U, Z]):
    """Process, observation and switch maps for one local state type T.

    Export and enter map whole estimates including local uncertainty.
    Sensor adapters must use identical measurement units, dimension and frame.
    """

    state: Estimate[T]
    model: ProcessModel[T, U]
    export: Callable[[Estimate[T]], Estimate[C]]
    enter: Callable[[Estimate[C]], Estimate[T]]
    sensor: Callable[[Z], Observation[T]]
    noise: Noise[T, U] | None = None
    algorithm: Rule = "ekf"

    def __post_init__(self) -> None:
        """Validate the prediction rule before the first transition."""
        ModeWeight.__post_init__(self)
        if self.algorithm == "hybrid":
            if self.model.partition(self.state.point) is None:
                raise ValueError("hybrid prediction requires a model partition")
        elif self.algorithm not in get_args(Algorithm.__value__):
            raise ValueError("unknown prediction algorithm")

    def common(self) -> Estimate[C]:
        """Return the shared marginal."""
        return self.export(self.state)

    def advance(
        self,
        *,
        retained: float,
        incoming: Sequence[Incoming[C]],
        control: U,
        dt: float,
    ) -> Self:
        """Keep the full local posterior on self transitions."""
        weights = [retained] if retained else []
        states = [self.state] if retained else []
        for item in incoming:
            local = self.enter(item.estimate)
            compatible(self.state, local)
            states.append(local)
            weights.append(item.mass)
        if not states:
            return replace(self, probability=0.0)
        total = sum(weights)
        mixed = mix(states, np.asarray(weights) / total)
        state = predict(
            mixed,
            model=self.model,
            control=control,
            dt=dt,
            noise=self.noise,
            algorithm=self.algorithm,
        )
        return replace(self, state=state, probability=destination_probability(total))

    def condition(
        self, data: Z, algorithm: Rule, max_nis: float | None
    ) -> Update[Self]:
        """Score and correct in local coordinates before common projection."""
        result = update(
            self.state, self.sensor(data), algorithm=algorithm, max_nis=max_nis
        )
        return result.with_state(
            replace(self, state=result.state) if result.accepted else self
        )


def _identity[T](value: T) -> T:
    return value


def shared_mode[T, U](
    *,
    name: str,
    probability: float,
    state: Estimate[T],
    model: ProcessModel[T, U],
    noise: Noise[T, U] | None = None,
    algorithm: Rule = "ekf",
) -> Mode[T, T, U, Observation[T]]:
    """Use identity maps and a shared observation when every mode has the same layout."""
    return Mode(
        name=name,
        probability=probability,
        state=state,
        model=model,
        noise=noise,
        algorithm=algorithm,
        export=_identity,
        enter=_identity,
        sensor=_identity,
    )


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Bank[C, U, Z]:
    """Ordered hypotheses exchanging estimates in one common geometry."""

    modes: tuple[Hypothesis[C, U, Z], ...]
    switching: TransitionModel[Hypothesis[C, U, Z]] | None = None

    @property
    def dominant(self) -> Hypothesis[C, U, Z]:
        """Return the most probable mode, breaking ties in bank order."""
        return max(self.modes, key=lambda mode: mode.probability)

    def __post_init__(self) -> None:
        """Check names and the probability simplex."""
        object.__setattr__(self, "modes", tuple(self.modes))
        validate(self.modes)

    def estimate(self) -> Estimate[C]:
        """Include within-mode uncertainty and spread between projected means."""
        active = [m for m in self.modes if m.probability]
        return mix(
            [m.common() for m in active], np.array([m.probability for m in active])
        )

    def predict(
        self,
        *,
        transition: ArrayLike | None = None,
        start: float | None = None,
        on_transition: Callable[[TransitionReport], None] | None = None,
        control: U,
        dt: float,
    ) -> Self:
        """Mix then predict. Rows are sources and columns are destinations.

        An explicit matrix overrides switching for this interval. Supply start
        in seconds for schedules and on_transition for a mass snapshot.
        """
        mass = transition_mass(
            self.modes,
            transition,
            self.switching,
            dt=dt,
            start=start,
            on_transition=on_transition,
        )
        # Only export sources that actually switch. Each projection can be
        # expensive and is identical for all destinations in this interval.
        incoming: list[list[Incoming[C]]] = [[] for _ in self.modes]
        for i, (source, row) in enumerate(zip(self.modes, mass, strict=True)):
            destinations = [j for j, w in enumerate(row) if i != j and w > 0]
            if destinations:
                common = source.common()
                for j in destinations:
                    incoming[j].append(Incoming(estimate=common, mass=float(row[j])))
        return replace(
            self,
            modes=tuple(
                mode.advance(
                    retained=float(mass[i, i]),
                    incoming=incoming[i],
                    control=control,
                    dt=dt,
                )
                for i, mode in enumerate(self.modes)
            ),
        )

    def update(
        self,
        data: Z,
        *,
        algorithm: Rule = "ekf",
        max_nis: float | None = None,
        on_mode: Callable[[Update[Hypothesis[C, U, Z]]], None] | None = None,
    ) -> Self:
        """Weight by Gaussian likelihood. Preserve the bank if every mode rejects.

        Optional on_mode receives each active mode's Update in bank order,
        including rejections. Its state carries the prior mode probability.
        Read posterior probabilities from the returned bank.
        """
        modes = reweight(
            self.modes, lambda mode: mode.condition(data, algorithm, max_nis), on_mode
        )
        return self if modes is None else replace(self, modes=modes)
