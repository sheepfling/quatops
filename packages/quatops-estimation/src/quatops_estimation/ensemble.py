"""Paired Monte Carlo comparisons for custom filters. Requires the ensemble extra."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from statistics import median

import numpy as np
from numpy.random import Generator, SeedSequence, default_rng
from scipy.stats import binomtest, chi2

from ._transform import error_bounds
from .inference import Estimate, Noise, ProcessModel, Rule
from .verification import Epoch, Step, replay

__all__ = ["Consistency", "Result", "Trial", "compare", "summary"]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Trial[T, U]:
    """Prior and repeatable nonempty history shared unchanged across methods."""

    prior: Estimate[T]
    epochs: Sequence[Epoch[T, U]]


@dataclass(frozen=True)
class Consistency:
    """Mean normalized squared error and nominal 95% chi-square reference range."""

    mean: float
    expected: int
    lower: float
    upper: float


def summary(scores: Sequence[float], dimension: int) -> Consistency:
    """Summarize independent NEES or NIS scores of the same dimension."""
    n = len(scores)
    if not n or type(dimension) is not int or dimension < 1:
        raise ValueError("expected scores and a positive integer dimension")
    if not np.isfinite(scores).all() or np.any(np.asarray(scores) < 0):
        raise ValueError("expected finite nonnegative scores")
    return Consistency(
        mean=float(np.mean(scores)),
        expected=dimension,
        lower=float(chi2.ppf(0.025, n * dimension) / n),
        upper=float(chi2.ppf(0.975, n * dimension) / n),
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class Result:
    """One rule's terminal statistics and per-history prediction plus update cost.

    Divergence bounds form an exact 95% binomial interval. Trial IDs are
    absolute, including first_trial. NEES is unavailable if any terminal
    factor lost rank. NIS follows terminal sensor order, including rejections.
    """

    algorithm: Rule
    update_algorithm: Rule
    trials: int
    nees: Consistency | None
    nis: tuple[Consistency, ...]
    diverged_trials: tuple[int, ...]
    divergence_lower: float
    divergence_upper: float
    minimum_observable_rank: int
    median_filter_seconds: float

    @property
    def divergence_rate(self) -> float:
        """Fraction of trials exceeding any axis limit at any posterior epoch."""
        return len(self.diverged_trials) / self.trials


@dataclass(frozen=True, slots=True, kw_only=True)
class _Outcome:
    terminal: Step
    rank: int
    seconds: float
    diverged: bool


def _result(
    algorithm: Rule, update_algorithm: Rule, rows: list[_Outcome], first_trial: int
) -> Result:
    n = len(rows)
    failures = tuple(i for i, row in enumerate(rows, first_trial) if row.diverged)
    interval = binomtest(len(failures), n).proportion_ci()
    nees = [row.terminal.nees for row in rows if row.terminal.nees is not None]
    sensors = rows[0].terminal.innovations
    dimensions = tuple(s.dimension for s in sensors)
    if any(
        tuple(s.dimension for s in row.terminal.innovations) != dimensions
        for row in rows
    ):
        raise ValueError(
            "terminal sensor count and dimensions must match across trials"
        )
    return Result(
        algorithm=algorithm,
        update_algorithm=update_algorithm,
        trials=n,
        nees=summary(nees, len(rows[0].terminal.error)) if len(nees) == n else None,
        nis=tuple(
            summary([row.terminal.innovations[i].nis for row in rows], m)
            for i, m in enumerate(dimensions)
        ),
        diverged_trials=failures,
        divergence_lower=float(interval.low),
        divergence_upper=float(interval.high),
        minimum_observable_rank=min(row.rank for row in rows),
        median_filter_seconds=median(row.seconds for row in rows),
    )


def compare[T, U](
    generate: Callable[[Generator], Trial[T, U]],
    *,
    model: ProcessModel[T, U],
    trials: int,
    limits: Sequence[float],
    seed: int = 0,
    first_trial: int = 0,
    algorithms: Sequence[Rule] = ("ekf", "ckf", "ukf", "hybrid"),
    update_algorithm: Rule | None = None,
    noise: Noise[T, U] | None = None,
    max_nis: float | None = None,
) -> list[Result]:
    """Replay each independent draw under every selected rule.

    Use the supplied generator for all random draws. Keep terminal sensor
    order and state coordinates fixed. By default each method uses its own
    update rule. Select a common update_algorithm to isolate prediction.
    The hybrid rule requires appropriate partitions. Errors abort with the
    seed and trial attached, so incomplete histories cannot bias the result.
    """
    if type(trials) is not int or trials < 1:
        raise ValueError("expected positive integer trials")
    if any(type(i) is not int or i < 0 for i in (seed, first_trial)):
        raise ValueError("expected nonnegative integer seed and first_trial")
    if not algorithms or len(set(algorithms)) != len(algorithms):
        raise ValueError("expected distinct algorithms and at least one method")
    outcomes: dict[Rule, list[_Outcome]] = {a: [] for a in algorithms}
    bounds = error_bounds(limits, len(limits))
    for i in range(first_trial, first_trial + trials):
        try:
            trial = generate(default_rng(SeedSequence(seed, spawn_key=(i,))))
            if len(trial.prior.factor) != len(bounds):
                raise ValueError("expected one divergence limit per local axis")
            for algorithm, rows in outcomes.items():
                trace = replay(
                    trial.prior,
                    trial.epochs,
                    model=model,
                    algorithm=algorithm,
                    update_algorithm=update_algorithm,
                    noise=noise,
                    max_nis=max_nis,
                )
                rows.append(
                    _Outcome(
                        terminal=trace.steps[-1],
                        rank=trace.observable_rank,
                        seconds=trace.filter_seconds,
                        diverged=any(
                            np.any(np.abs(step.error) > bounds) for step in trace.steps
                        ),
                    )
                )
        except Exception as exc:
            exc.add_note(f"ensemble seed={seed}, first_trial={i}, trials=1")
            raise
    return [
        _result(
            a, a if update_algorithm is None else update_algorithm, rows, first_trial
        )
        for a, rows in outcomes.items()
    ]
