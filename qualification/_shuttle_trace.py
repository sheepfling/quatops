"""Shared rotating-frame measurements for diagrams and the attitude movie."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Self

import numpy as np

from qualification.orbital import RADIUS, SPIN
from qualification.shuttle import Phase
from qualification.shuttle_study import Study
from qualification.winged import Touchdown


def norm(a: np.ndarray) -> np.ndarray:
    return np.linalg.norm(a, axis=-1)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Flight:
    study: Study
    time: np.ndarray
    phase: np.ndarray
    position: np.ndarray
    altitude: np.ndarray
    relative: np.ndarray
    speed: np.ndarray
    up: np.ndarray
    attitude: np.ndarray
    contact: Touchdown

    @classmethod
    def measure(
        cls,
        study: Study,
        *,
        time: np.ndarray,
        phase: np.ndarray,
        position: np.ndarray,
        velocity: np.ndarray,
        attitude: np.ndarray,
    ) -> Self:
        radius = norm(position)
        relative = velocity - np.cross([0.0, 0.0, SPIN], position)
        return cls(
            study=study,
            time=time,
            phase=phase,
            position=position,
            altitude=radius - RADIUS,
            relative=relative,
            speed=norm(relative),
            up=position / radius[:, None],
            attitude=attitude,
            contact=study.runway.contact(position[-1], velocity[-1], float(time[-1])),
        )

    def end(self, phase: Phase) -> int:
        return int(np.flatnonzero(self.phase == phase.value)[-1])

    @classmethod
    def from_trace(cls, data: Mapping[str, np.ndarray]) -> Self:
        return cls.measure(
            Study.model_validate_json(str(data["study"])),
            time=data["seconds"],
            phase=data["phase"],
            position=data["position"],
            velocity=data["velocity"],
            attitude=data["attitude_xyzw"],
        )
