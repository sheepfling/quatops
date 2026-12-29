"""Pydantic v2 boundary for named IMM switching policies."""

from functools import lru_cache
from typing import Annotated, Literal, Self

import numpy as np
from pydantic import Field, model_validator

from ._config import Config
from .switching import (
    ContinuousTimeMarkov,
    FixedTransition,
    ModeWeight,
    ScheduledTransition,
    Stage,
    TransitionModel,
)

__all__ = [
    "Destination",
    "Dwell",
    "DwellTime",
    "Fixed",
    "Policy",
    "Rate",
    "RateRow",
    "Rates",
    "Row",
    "Schedule",
    "ScheduledStage",
    "SwitchingConfig",
]


class Destination(Config, frozen=True):
    """One named probability in a discrete or conditional jump distribution."""

    name: Annotated[str, Field(description="Destination mode name.", pattern=r"\S")]
    probability: Annotated[
        float,
        Field(description="Probability assigned to this destination.", ge=0, le=1),
    ]


class Row(Config, frozen=True):
    """Distribution over named destinations from one source mode."""

    name: Annotated[str, Field(description="Source mode name.", pattern=r"\S")]
    destinations: Annotated[
        tuple[Destination, ...],
        Field(description="Outgoing probabilities summing to one.", min_length=1),
    ]


class Dwell(Row, frozen=True):
    """Exponential holding time and destination distribution on leaving."""

    seconds: Annotated[
        float,
        Field(
            description="Mean residence time before the next jump, in seconds.", gt=0
        ),
    ]


class Rate(Config, frozen=True):
    """One off-diagonal continuous-time jump rate."""

    name: Annotated[
        str, Field(description="Distinct destination mode name.", pattern=r"\S")
    ]
    per_second: Annotated[
        float, Field(description="Instantaneous jump rate in inverse seconds.", ge=0)
    ]


class RateRow(Config, frozen=True):
    """Outgoing intensities from one mode, empty for an absorbing mode."""

    name: Annotated[str, Field(description="Source mode name.", pattern=r"\S")]
    destinations: Annotated[
        tuple[Rate, ...],
        Field(description="Rates to other modes. Omitted edges have zero rate."),
    ]


class Fixed(Config, frozen=True):
    """Discrete probabilities applied once per prediction."""

    kind: Annotated[
        Literal["fixed"], Field(description="Select per-step probabilities.")
    ]
    rows: Annotated[
        tuple[Row, ...],
        Field(
            description="One probability distribution per mode, including self transitions.",
            min_length=1,
        ),
    ]


class DwellTime(Config, frozen=True):
    """Specify switching in terms of expected time spent in each mode."""

    kind: Annotated[
        Literal["dwell"], Field(description="Select exponential residence times.")
    ]
    rows: Annotated[
        tuple[Dwell, ...],
        Field(
            description="Holding times and conditional exit probabilities for every mode.",
            min_length=1,
        ),
    ]


class Rates(Config, frozen=True):
    """Continuous-time generator specified by its off-diagonal rates."""

    kind: Annotated[
        Literal["rates"], Field(description="Select continuous-time jump intensities.")
    ]
    rows: Annotated[
        tuple[RateRow, ...],
        Field(description="Outgoing rates for every mode.", min_length=1),
    ]


type Policy = Annotated[Fixed | Rates | DwellTime, Field(discriminator="kind")]


class ScheduledStage(Config, frozen=True):
    """Policy activated at an absolute time."""

    start: Annotated[
        float,
        Field(description="Inclusive start time in seconds on the caller's clock."),
    ]
    policy: Annotated[Policy, Field(description="Switching law until the next event.")]


class Schedule(Config, frozen=True):
    """Time-ordered sequence of switching laws for the same bank."""

    kind: Annotated[
        Literal["schedule"], Field(description="Select a time-dependent switching law.")
    ]
    stages: Annotated[
        tuple[ScheduledStage, ...],
        Field(description="Stages in strictly increasing time order.", min_length=1),
    ]


def _compile(policy: Policy) -> FixedTransition | ContinuousTimeMarkov:
    names = tuple(row.name for row in policy.rows)
    indices = {name: i for i, name in enumerate(names)}
    data = np.zeros((len(names), len(names)))
    for i, row in enumerate(policy.rows):
        seen: set[str] = set()
        for dest in row.destinations:
            if dest.name not in indices or dest.name in seen:
                raise ValueError(
                    f"unknown or duplicate destination {dest.name!r} in {row.name!r}"
                )
            seen.add(dest.name)
            if not isinstance(policy, Fixed) and dest.name == row.name:
                raise ValueError("continuous-time jumps must change mode")
            data[i, indices[dest.name]] = (
                dest.per_second if isinstance(dest, Rate) else dest.probability
            )
        if isinstance(row, Dwell):
            if abs(data[i].sum() - 1.0) > 1e-12:
                raise ValueError("conditional exit probabilities must sum to one")
            data[i] /= row.seconds
    if isinstance(policy, Fixed):
        return FixedTransition(names=names, probabilities=data)
    np.fill_diagonal(data, -data.sum(axis=1))
    return ContinuousTimeMarkov(names=names, generator=data)


# Key the bounded cache by the immutable input graph. Pydantic copies
# instance attributes even when model_copy replaces the policy.
@lru_cache(maxsize=16)
def _runtime(policy: Policy | Schedule) -> TransitionModel[ModeWeight]:
    if isinstance(policy, Schedule):
        stages: list[Stage[ModeWeight]] = []
        names: set[str] | None = None
        for entry in policy.stages:
            model = _compile(entry.policy)
            if names is not None and names != set(model.names):
                raise ValueError("all stages must use the same mode names")
            names = set(model.names)
            stages.append(Stage(start=entry.start, model=model))
        return ScheduledTransition(stages=tuple(stages))
    return _compile(policy)


class SwitchingConfig(Config, frozen=True):
    """Validate one named switching graph and compile it once at ingestion."""

    policy: Annotated[
        Fixed | Rates | DwellTime | Schedule,
        Field(
            description="Named switching law or schedule for the bank.",
            discriminator="kind",
        ),
    ]

    @model_validator(mode="after")
    def _validate_graph(self) -> Self:
        # Compile here so graph errors are reported during parsing. The cache
        # is derived data, excluded from Pydantic equality and serialization.
        _ = self.runtime
        return self

    @property
    def runtime(self) -> TransitionModel[ModeWeight]:
        """Return the compiled policy, independent of the serialized document."""
        return _runtime(self.policy)
