"""Streaming consistency and motion scores for arbitrary navigation experiments."""

from collections.abc import Iterable
from dataclasses import dataclass
from itertools import groupby
from math import degrees, isfinite, sqrt

import numpy as np

from qualification.experiment import Result, Sample
from qualification.imm_replay import Posterior
from quatops.python import hamilton
from quatops_estimation.switching import ModeWeight

__all__ = ["Errors", "Segment", "Statistics", "summarize"]


def _nees(error: np.ndarray, covariance: np.ndarray) -> float | None:
    # A constrained model can have deterministic axes. A pseudoinverse
    # would silently discard errors along them and change the statistic.
    try:
        factor = np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError:
        return None
    white = np.linalg.solve(factor, error)
    return float(white @ white)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Errors:
    """Reference minus estimate in world PV and local attitude coordinates."""

    pv: np.ndarray
    angle: np.ndarray
    pv_nees: float | None
    attitude_nees: float | None


@dataclass(frozen=True, slots=True, kw_only=True)
class Segment[P]:
    """One contiguous phase with time-weighted vector RMS, NEES and mode mass.

    NIS averages count each available fix once. PV has three components per
    enabled GPS channel. Attitude and tracker statistics have three components.
    A singular marginal at any endpoint makes its segment NEES unavailable.
    """

    phase: P
    samples: int
    seconds: float
    end_s: float
    position_m: float
    velocity_m_s: float
    acceleration_m_s2: float
    attitude_deg: float
    peak_position_m: float
    peak_velocity_m_s: float
    mean_pv_nees: float | None
    mean_attitude_nees: float | None
    fixes: int
    stars: int
    pv_dimension: int | None
    mean_pv_nis: float | None
    mean_star_nis: float | None
    mean_probabilities: tuple[ModeWeight, ...]


class Statistics:
    """Accumulate one segment, including variable-duration preintegrated blocks."""

    def __init__(self) -> None:
        self._samples = self._fixes = self._stars = 0
        self._duration = self._end = 0.0
        self._angle = self._position = self._velocity = self._acceleration = 0.0
        self._peak_position = self._peak_velocity = 0.0
        self._pv_nees: float | None = 0.0
        self._attitude_nees: float | None = 0.0
        self._pv_nis = self._star_nis = 0.0
        self._pv_dimension: int | None = None
        self._mass: dict[str, float] = {}
        self.last_pv_nis: float | None = None

    def add[P](
        self,
        reference: Sample[P],
        estimate: Posterior,
        *,
        dt: float,
        acceleration: np.ndarray,
        samples: int = 1,
    ) -> Errors:
        """Score an endpoint against the mean world acceleration over dt seconds."""
        if not isfinite(dt) or dt <= 0 or samples < 1:
            raise ValueError("expected positive duration and sample count")
        pv_white = estimate.pv_white
        if pv_white is not None and self._pv_dimension not in (None, len(pv_white)):
            raise ValueError("cannot average GPS innovations of different dimensions")
        state = estimate.state
        pv = np.concatenate(
            [reference.position - state.position, reference.velocity - state.velocity]
        )
        angle = np.asarray(
            hamilton.boxminus(
                hamilton.from_xyzw(reference.attitude.as_quat()),
                state.attitude,
                frame="body",
            )
        )
        errors = Errors(
            pv=pv,
            angle=angle,
            pv_nees=_nees(pv, state.covariance[:6, :6]),
            attitude_nees=_nees(angle, state.covariance[6:9, 6:9]),
        )
        self._samples += samples
        self._duration += dt
        self._end = reference.seconds
        offset = float(np.linalg.norm(pv[:3]))
        speed_error = float(np.linalg.norm(pv[3:]))
        self._peak_position = max(self._peak_position, offset)
        self._peak_velocity = max(self._peak_velocity, speed_error)
        self._position += dt * offset**2
        self._velocity += dt * speed_error**2
        self._angle += dt * float(angle @ angle)
        delta = estimate.acceleration - acceleration
        self._acceleration += dt * float(delta @ delta)
        self._pv_nees = (
            self._pv_nees + dt * errors.pv_nees
            if self._pv_nees is not None and errors.pv_nees is not None
            else None
        )
        self._attitude_nees = (
            self._attitude_nees + dt * errors.attitude_nees
            if self._attitude_nees is not None and errors.attitude_nees is not None
            else None
        )
        if pv_white is not None:
            self._pv_dimension = len(pv_white)
            self.last_pv_nis = float(pv_white @ pv_white)
            self._pv_nis += self.last_pv_nis
            self._fixes += 1
        if (star := estimate.star_white) is not None:
            self._star_nis += float(star @ star)
            self._stars += 1
        for mode in estimate.bank.modes:
            self._mass[mode.name] = (
                self._mass.get(mode.name, 0.0) + dt * mode.probability
            )
        return errors

    def extend(self, other: "Statistics") -> None:
        """Append another segment, retaining raw time integrals and per-fix counts."""
        if not other._samples:
            return
        if other._pv_dimension is not None:
            if self._pv_dimension not in (None, other._pv_dimension):
                raise ValueError(
                    "cannot average GPS innovations of different dimensions"
                )
            self._pv_dimension = other._pv_dimension
            self.last_pv_nis = other.last_pv_nis
        self._samples += other._samples
        self._end = other._end
        self._duration += other._duration
        self._position += other._position
        self._velocity += other._velocity
        self._acceleration += other._acceleration
        self._angle += other._angle
        self._peak_position = max(self._peak_position, other._peak_position)
        self._peak_velocity = max(self._peak_velocity, other._peak_velocity)
        self._pv_nees = (
            None
            if self._pv_nees is None or other._pv_nees is None
            else self._pv_nees + other._pv_nees
        )
        self._attitude_nees = (
            None
            if self._attitude_nees is None or other._attitude_nees is None
            else self._attitude_nees + other._attitude_nees
        )
        self._pv_nis += other._pv_nis
        self._fixes += other._fixes
        self._star_nis += other._star_nis
        self._stars += other._stars
        for name, mass in other._mass.items():
            self._mass[name] = self._mass.get(name, 0.0) + mass

    def summary[P](self, phase: P) -> Segment[P]:
        """Report the elapsed-time means, preserving the caller's label and mode names."""
        dt = self._duration
        if not dt:
            raise ValueError("expected at least one interval")
        return Segment(
            phase=phase,
            samples=self._samples,
            seconds=dt,
            end_s=self._end,
            position_m=sqrt(self._position / dt),
            velocity_m_s=sqrt(self._velocity / dt),
            acceleration_m_s2=sqrt(self._acceleration / dt),
            attitude_deg=degrees(sqrt(self._angle / dt)),
            peak_position_m=self._peak_position,
            peak_velocity_m_s=self._peak_velocity,
            mean_pv_nees=self._pv_nees / dt if self._pv_nees is not None else None,
            mean_attitude_nees=self._attitude_nees / dt
            if self._attitude_nees is not None
            else None,
            fixes=self._fixes,
            stars=self._stars,
            pv_dimension=self._pv_dimension,
            mean_pv_nis=self._pv_nis / self._fixes if self._fixes else None,
            mean_star_nis=self._star_nis / self._stars if self._stars else None,
            mean_probabilities=tuple(
                ModeWeight(name=name, probability=mass / dt)
                for name, mass in self._mass.items()
            ),
        )


def summarize[P](rows: Iterable[Result[P, Posterior]]) -> list[Segment[P]]:
    """Score consecutive phase runs in order, retaining repeat visits separately."""
    segments = []
    for phase, history in groupby(rows, key=lambda row: row.reference.phase):
        totals = Statistics()
        for row in history:
            totals.add(
                row.reference,
                row.estimate,
                dt=row.inputs.dt,
                acceleration=row.reference.acceleration,
            )
        segments.append(totals.summary(phase))
    return segments
