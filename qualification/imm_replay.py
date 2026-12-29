"""Replay named navigation hypotheses on a sensor stream from any vehicle."""

from collections.abc import Callable, Collection, Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from functools import partial
from math import isclose

import numpy as np
from scipy.linalg import block_diag

from qualification.experiment import Fix, Inputs, Observation, Result
from quatops.python import hamilton
from quatops_estimation.eskf import MotionModel, State, TranslationModel
from quatops_estimation.imm import Bank, Mode
from quatops_estimation.measurements import GpsPosition, StarTracker, WorldVelocity
from quatops_estimation.navigation_config import NavigationSetup
from quatops_estimation.switching import TransitionReport, validate_transition

__all__ = ["Posterior", "correct", "replay"]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Posterior:
    """Fused posterior, interval acceleration and whitened pre-fit innovations.

    The bank retains each model's full state. The shared state includes
    between-model covariance. PV contains enabled GPS components in position,
    velocity order. Missing measurements have no innovation.
    """

    bank: Bank
    acceleration: np.ndarray
    pv_white: np.ndarray | None
    star_white: np.ndarray | None
    state: State = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "state", self.bank.estimate())


def _whiten(
    state: State, observations: Sequence[GpsPosition | WorldVelocity | StarTracker]
) -> np.ndarray:
    """Use the joint prior, including antenna attitude and PV cross-covariance."""
    residual = np.concatenate([m.residual(state) for m in observations])
    h = np.vstack([m.jacobian(state) for m in observations])
    noise = block_diag(*(m.covariance for m in observations))
    covariance = h @ state.covariance @ h.T + noise
    return np.linalg.solve(np.linalg.cholesky(covariance), residual)


def correct(
    bank: Bank,
    *,
    setup: NavigationSetup,
    fix: Fix | None,
    star: hamilton.Quaternion | None,
    acceleration: np.ndarray,
    constrain: Callable[[Bank, Bank], Bank] | None = None,
) -> Posterior:
    """Fuse enabled GPS components, then the tracker, with common EKF updates.

    Pass interval-mean world acceleration in m/s² for scoring. A physical
    constraint may compare the prior and candidate after each receiver.
    """
    pv: list[GpsPosition | WorldVelocity] = []
    if fix is not None:
        if setup.position_std is not None:
            pv.append(setup.gps(tuple(fix.position)))
        if setup.velocity_std is not None:
            pv.append(setup.velocity(tuple(fix.velocity)))
    pv_white = star_white = None
    if pv:
        pv_white = _whiten(bank.estimate(), pv)
        before = bank
        for measurement in pv:
            bank = bank.update(measurement)
        if constrain is not None:
            bank = constrain(before, bank)
    if star is not None and setup.attitude_std is not None:
        tracker = setup.star(star)
        star_white = _whiten(bank.estimate(), [tracker])
        before = bank
        bank = bank.update(tracker)
        if constrain is not None:
            bank = constrain(before, bank)
    return Posterior(
        bank=bank, acceleration=acceleration, pv_white=pv_white, star_white=star_white
    )


def _transition(
    bank: Bank, *, allowed: Collection[str] | None, start: float, dt: float
) -> np.ndarray | None:
    """Condition each source on permitted destinations without inventing edges."""
    n = len(bank.modes)
    if allowed is None:
        return None if bank.switching is not None else np.eye(n)
    if isinstance(allowed, str) or not allowed or len(set(allowed)) != len(allowed):
        raise ValueError("expected a nonempty collection of distinct mode names")
    unknown = set(allowed).difference(m.name for m in bank.modes)
    if unknown:
        raise ValueError(f"unknown eligible modes: {sorted(unknown)}")
    matrix = (
        bank.switching.matrix(bank.modes, dt=dt, start=start)
        if bank.switching is not None
        else np.eye(n)
    )
    validate_transition(matrix, n)
    # A fixed policy can return a read-only matrix reused by future steps.
    gated = np.where([m.name in allowed for m in bank.modes], matrix, 0.0)
    for i, total in enumerate(gated.sum(axis=1)):
        if total > 0:
            gated[i] /= total
        elif bank.modes[i].probability > 0:
            raise ValueError(f"no eligible transition from {bank.modes[i].name!r}")
        else:
            # The row carries no mass. Keep the policy's valid unused row.
            gated[i] = matrix[i]
    return gated


def replay[P](
    observations: Iterable[Observation[P]],
    *,
    setup: NavigationSetup,
    eligible: Callable[[Bank, Inputs], Collection[str] | None] | None = None,
    model: Callable[[Inputs, Mode], MotionModel | TranslationModel] | None = None,
    on_transition: Callable[[TransitionReport], None] | None = None,
) -> Iterator[Result[P, Posterior]]:
    """Advance an IMM on contiguous intervals starting at time zero.

    The bank supplies the switching law (identity if absent). An optional
    eligibility rule restricts destinations by exact mode name before mixing.
    Return None to allow all. An active source must retain a reachable target.
    Optional model updates supply controls such as measured specific force.
    The gate sees the previous bank. The model callback sees each active
    destination after mixing. Both receive measurements without truth.

    Acceleration is the change from the previous fused velocity to the
    predicted velocity divided by dt, before endpoint corrections.
    """
    bank = setup.bank
    state = bank.estimate()
    start = 0.0
    for row in observations:
        inputs = row.inputs
        dt = inputs.dt
        if not isclose(inputs.seconds - start, dt, abs_tol=1e-9):
            raise ValueError("expected contiguous observation intervals from zero")
        allowed = eligible(bank, inputs) if eligible is not None else None
        transition = _transition(bank, allowed=allowed, start=start, dt=dt)
        predicted = bank.advance(
            setup.control(tuple(inputs.gyro), dt=dt),
            dt=dt,
            start=start,
            transition=transition,
            on_transition=on_transition,
            model_for=partial(model, inputs) if model is not None else None,
        )
        # All modes share world velocity. Average the small increments directly
        # without fusing a second attitude and covariance just for this score.
        delta = np.zeros(3)
        for mode in predicted.modes:
            if mode.probability:
                delta += mode.probability * np.subtract(
                    mode.state.velocity, state.velocity
                )
        result = correct(
            predicted,
            setup=setup,
            fix=inputs.fix,
            star=inputs.star,
            acceleration=delta / dt,
        )
        bank = result.bank
        state = result.state
        start = inputs.seconds
        yield Result(reference=row.reference, inputs=inputs, estimate=result)
