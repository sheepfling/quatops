"""Opt-in local contract and predictive moment checks for custom filter models."""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from math import isfinite
from time import perf_counter_ns

import numpy as np

from ._sigma import split
from ._transform import checked_matrix, error_bounds
from .inference import (
    ContinuousNoise,
    Estimate,
    Noise,
    NoiseFactor,
    Observation,
    Partition,
    ProcessModel,
    Rule,
    predict,
    update,
)

__all__ = [
    "Check",
    "Epoch",
    "Innovation",
    "Replay",
    "Report",
    "Settings",
    "Step",
    "replay",
    "verify_observation",
    "verify_process",
    "verify_space",
]


@dataclass(frozen=True, slots=True, kw_only=True)
class Settings:
    """Local probe radius, numerical tolerances and seeded sampling budget.

    The radius is in local error units. Sampling limits add sigma standard
    errors to the absolute and relative numerical allowances.
    """

    radius: float = 0.05
    atol: float = 1e-7
    rtol: float = 1e-5
    samples: int = 2048
    seed: int = 0
    sigma: float = 5.0

    def __post_init__(self) -> None:
        """Reject invalid tolerances and sample budgets."""
        if type(self.samples) is not int or self.samples < 2:
            raise ValueError("expected at least two samples")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("expected a nonnegative integer seed")
        for value in (self.radius, self.atol, self.sigma):
            if not isfinite(value) or value <= 0:
                raise ValueError("radius, atol and sigma must be positive and finite")
        if not isfinite(self.rtol) or self.rtol < 0:
            raise ValueError("expected nonnegative finite rtol")


@dataclass(frozen=True, slots=True, kw_only=True)
class Check:
    """Worst component of one comparison, in units of its allowed error."""

    name: str
    index: tuple[int, ...]
    ratio: float

    @property
    def passed(self) -> bool:
        """Whether all components met their limits."""
        return self.ratio <= 1


@dataclass(frozen=True, slots=True, kw_only=True)
class Report:
    """Numerical comparisons at a single prior with reproducible settings."""

    settings: Settings
    checks: tuple[Check, ...]

    @property
    def passed(self) -> bool:
        """Whether all executed checks passed."""
        return all(check.passed for check in self.checks)

    def assert_valid(self) -> None:
        """Raise AssertionError listing every failed comparison and worst index."""
        if not self.passed:
            raise AssertionError(
                "\n".join(
                    f"{c.name} at {c.index} exceeded tolerance by a factor of {c.ratio:.4g}"
                    for c in self.checks
                    if not c.passed
                )
            )


def _check(
    name: str,
    actual: np.ndarray,
    expected: np.ndarray,
    settings: Settings,
    stderr: np.ndarray | None = None,
) -> Check:
    if actual.shape != expected.shape:
        raise ValueError(f"{name} expected shape {expected.shape}, got {actual.shape}")
    limit = settings.atol + settings.rtol * np.abs(expected)
    if stderr is not None:
        limit += settings.sigma * stderr
    ratios = np.abs(actual - expected) / limit
    if not np.isfinite(ratios).all() or not np.isfinite(limit).all():
        raise ValueError(f"{name} requires finite values")
    index = tuple(int(i) for i in np.unravel_index(np.argmax(ratios), ratios.shape))
    return Check(name=name, index=index, ratio=float(ratios[index]))


def _derivative(function: Callable[[np.ndarray], np.ndarray], n: int) -> np.ndarray:
    step = 1e-5
    return np.column_stack(
        [(function(d) - function(-d)) / (2 * step) for d in step * np.eye(n)]
    )


def verify_space[T](prior: Estimate[T], *, settings: Settings = Settings()) -> Report:
    """Check local inversion and reset transport at zero and displaced points."""
    space, base = prior.space, prior.point
    n = len(prior.factor)
    probe = settings.radius * np.linspace(0.5, 1, n)
    offsets = np.vstack([np.zeros(n), settings.radius * np.eye(n), probe, -probe])
    recovered = np.array([space.minus(space.plus(base, d), base) for d in offsets])
    checks = [_check("space.roundtrip", recovered, offsets, settings)]
    for delta in (offsets[0], probe, -probe):
        reference = space.plus(base, delta)
        numerical = _derivative(
            lambda d, delta=delta, reference=reference: space.minus(
                space.plus(base, delta + d), reference
            ),
            n,
        )
        checks.append(
            _check("space.reset", space.reset(base, delta), numerical, settings)
        )
    return Report(settings=settings, checks=tuple(checks))


def _partition_checks[T](
    prior: Estimate[T],
    partition: Partition,
    evaluate: Callable[[np.ndarray], np.ndarray],
    response: Callable[[T, np.ndarray], np.ndarray | None],
    settings: Settings,
) -> list[Check]:
    n = len(prior.factor)
    split(prior.factor, partition.nonlinear, partition.linear)
    basis = settings.radius * np.eye(n)
    linear = basis[:, partition.linear]
    omitted = sorted(set(range(n)).difference(partition.linear, partition.nonlinear))
    checks: list[Check] = []
    # Exercise mixed terms even when the prior has zero variance along an axis.
    offset = np.linspace(0.5, 1, n) * settings.radius
    for anchor in (np.zeros(n), offset, -offset):
        center = evaluate(anchor)
        if omitted:
            variation = np.column_stack(
                [evaluate(anchor + d) - center for d in basis[omitted]]
            )
            checks.append(
                _check(
                    "partition.invariant", variation, np.zeros_like(variation), settings
                )
            )
        if partition.linear:
            increments = np.column_stack(
                [evaluate(anchor + d) - center for d in linear.T]
            )
            probes = np.column_stack([-linear, 2 * linear, linear.sum(axis=1)])
            observed = np.column_stack(
                [evaluate(anchor + d) - center for d in probes.T]
            )
            expected = np.column_stack(
                [-increments, 2 * increments, increments.sum(axis=1)]
            )
            checks.append(_check("partition.affine", observed, expected, settings))
            mapped = response(prior.space.plus(prior.point, anchor), linear)
            if mapped is not None:
                checks.append(
                    _check("partition.linear_response", mapped, increments, settings)
                )
    return checks


def _verify[T](
    prior: Estimate[T],
    *,
    error: Callable[[T], np.ndarray],
    derivative: Callable[[T], np.ndarray],
    jacobian: np.ndarray | None,
    partition: Partition | None,
    response: Callable[[T, np.ndarray], np.ndarray | None],
    covariance: np.ndarray,
    settings: Settings,
) -> Report:
    checks = list(verify_space(prior, settings=settings).checks)
    n = len(prior.factor)

    def point(d: np.ndarray) -> T:
        return prior.space.plus(prior.point, d)

    if jacobian is not None:
        numerical = _derivative(lambda d: derivative(point(d)), n)
        checks.append(_check("jacobian", jacobian, numerical, settings))
    if partition is not None:
        checks.extend(
            _partition_checks(
                prior, partition, lambda d: error(point(d)), response, settings
            )
        )

    rng = np.random.default_rng(settings.seed)
    offsets = rng.standard_normal((settings.samples, n)) @ prior.factor.T
    errors = np.array([error(point(d)) for d in offsets])
    count = settings.samples
    mean = errors.mean(axis=0)
    centered = errors - mean
    empirical = centered.T @ centered / (count - 1)
    checks.append(
        _check(
            "sampling.mean",
            mean,
            np.zeros(len(covariance)),
            settings,
            np.sqrt(np.diag(empirical) / count),
        )
    )
    # Estimate variance of each centered product without a samples x m x m array.
    squares = centered**2
    product_mean = centered.T @ centered / count
    variance = squares.T @ squares / count - product_mean**2
    checks.append(
        _check(
            "sampling.covariance",
            empirical,
            covariance,
            settings,
            np.sqrt(np.maximum(variance, 0) / (count - 1)),
        )
    )
    return Report(settings=settings, checks=tuple(checks))


def _matrix(noise: np.ndarray | NoiseFactor) -> np.ndarray:
    if isinstance(noise, NoiseFactor):
        return noise.columns @ noise.columns.T
    return noise


def verify_process[T, U](
    prior: Estimate[T],
    *,
    model: ProcessModel[T, U],
    control: U,
    dt: float,
    noise: Noise[T, U] | None = None,
    algorithm: Rule = "ekf",
    settings: Settings = Settings(),
) -> Report:
    """Compare prediction with sampled propagation and check all supplied hooks.

    Use deterministic callbacks. Invalid inference inputs and chart failures
    propagate as exceptions. Independent additive noise is removed analytically.
    """
    predicted = predict(
        prior, model=model, control=control, dt=dt, noise=noise, algorithm=algorithm
    )
    covariance = predicted.covariance
    if noise is not None:
        q = noise(prior.point, control, dt)
        covariance -= _matrix(q.discrete(dt) if isinstance(q, ContinuousNoise) else q)
    nominal = model.propagate(prior.point, control, dt)

    def difference(point: T, reference: T) -> np.ndarray:
        return prior.space.minus(model.propagate(point, control, dt), reference)

    return _verify(
        prior,
        error=lambda p: difference(p, predicted.point),
        derivative=lambda p: difference(p, nominal),
        jacobian=model.jacobian(prior.point, control, dt),
        partition=model.partition(prior.point),
        response=lambda p, d: model.linear_response(p, control, dt, predicted.point, d),
        covariance=covariance,
        settings=settings,
    )


def verify_observation[T](
    prior: Estimate[T],
    measurement: Observation[T],
    *,
    algorithm: Rule = "ekf",
    settings: Settings = Settings(),
) -> Report:
    """Compare innovation moments and predicted derivatives in fixed residual axes.

    Supply a deterministic observation with residuals comparable across samples.
    Invalid noise, dimensions and chart excursions raise as in update.
    """
    result = update(prior, measurement, algorithm=algorithm)
    partition = measurement.partition(prior.point)
    if measurement.linear and partition is None:
        partition = Partition(nonlinear=(), linear=tuple(range(len(prior.factor))))
    return _verify(
        prior,
        error=lambda p: result.innovation - measurement.residual(p),
        derivative=lambda p: -measurement.residual(p),
        jacobian=measurement.jacobian(prior.point),
        partition=partition,
        response=measurement.linear_response,
        covariance=result.innovation_covariance
        - _matrix(measurement.noise(prior.point)),
        settings=settings,
    )


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Epoch[T, U]:
    """Control held for dt seconds, then ordered readings and independent end truth."""

    dt: float
    control: U
    truth: T
    measurements: tuple[Observation[T], ...] = ()


@dataclass(frozen=True, slots=True, kw_only=True)
class Innovation:
    """Pre-gate normalized innovation squared and its nominal degrees of freedom."""

    nis: float
    dimension: int
    accepted: bool


@dataclass(frozen=True, slots=True, kw_only=True)
class Step:
    """Posterior truth error in local coordinates and readings in input order.

    NEES is unavailable for rank-deficient factors. The condition number
    refers to the full posterior covariance in the supplied coordinate units.
    """

    seconds: float
    error: tuple[float, ...]
    nees: float | None
    covariance_condition: float
    innovations: tuple[Innovation, ...]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Replay[T]:
    """Final estimate, time history and local accepted-sensor observability.

    filter_seconds measures only prediction and update calls, including
    model callbacks. It excludes scoring and open-loop linearization.
    """

    final: Estimate[T]
    steps: tuple[Step, ...]
    observable_rank: int
    singular_values: tuple[float, ...]
    filter_seconds: float = 0.0

    def settled_at(self, limits: Sequence[float]) -> float | None:
        """First epoch after which every absolute error stays within its axis limit.

        Return None if the terminal error exceeds a limit. This describes
        only the observed horizon, which may end with a single passing epoch.
        """
        bounds = error_bounds(limits, len(self.final.factor))
        settled = None
        for step in reversed(self.steps):
            if np.any(np.abs(step.error) > bounds):
                break
            settled = step.seconds
        return settled


def _step[T](
    state: Estimate[T], truth: T, seconds: float, innovations: list[Innovation]
) -> Step:
    error = state.space.minus(truth, state.point)
    factor = state.factor
    if error.shape != (len(factor),) or not np.isfinite(error).all():
        raise ValueError("invalid local truth error")
    singular = np.linalg.svd(factor, compute_uv=False)
    if singular[-1] <= singular[0] * len(factor) * np.finfo(float).eps:
        nees = None
        condition = float("inf")
    else:
        whitened = np.linalg.solve(factor, error)
        nees = float(whitened @ whitened)
        condition = float(singular[0] / singular[-1]) ** 2
    return Step(
        seconds=seconds,
        error=tuple(float(x) for x in error),
        nees=nees,
        covariance_condition=condition,
        innovations=tuple(innovations),
    )


def replay[T, U](
    prior: Estimate[T],
    epochs: Iterable[Epoch[T, U]],
    *,
    model: ProcessModel[T, U],
    noise: Noise[T, U] | None = None,
    algorithm: Rule = "ekf",
    update_algorithm: Rule | None = None,
    max_nis: float | None = None,
    rank_rtol: float | None = None,
) -> Replay[T]:
    """Run a deterministic model against a nonempty independent truth history.

    Use the prediction rule for updates unless overridden. The optional NIS
    gate applies to every reading. Compute local observability along a separate
    open-loop nominal trajectory starting at the prior, with supplied Jacobians
    or centered differences. Only accepted readings contribute rows. Callbacks
    must be repeatable and valid along both trajectories. Set rank_rtol to
    discard singular values at or below this fraction of the largest value.
    The default uses machine epsilon times the larger matrix dimension.
    """
    if rank_rtol is not None and (not isfinite(rank_rtol) or not 0 <= rank_rtol < 1):
        raise ValueError("expected rank_rtol in [0, 1)")
    state = prior
    space = prior.space
    n = len(prior.factor)
    nominal = prior.point
    transition = np.eye(n)
    rows: list[np.ndarray] = []
    steps: list[Step] = []
    seconds = 0.0
    elapsed = 0
    for epoch in epochs:
        start = perf_counter_ns()
        state = predict(
            state,
            model=model,
            control=epoch.control,
            dt=epoch.dt,
            noise=noise,
            algorithm=algorithm,
        )
        elapsed += perf_counter_ns() - start
        seconds += epoch.dt
        base = nominal
        nominal = model.propagate(base, epoch.control, epoch.dt)
        f = model.jacobian(base, epoch.control, epoch.dt)
        if f is None:
            f = _derivative(
                lambda d, base=base, epoch=epoch, nominal=nominal: space.minus(
                    model.propagate(space.plus(base, d), epoch.control, epoch.dt),
                    nominal,
                ),
                n,
            )
        transition = checked_matrix(f, n, n) @ transition
        innovations: list[Innovation] = []
        for sensor in epoch.measurements:
            start = perf_counter_ns()
            result = update(
                state,
                sensor,
                algorithm=algorithm if update_algorithm is None else update_algorithm,
                max_nis=max_nis,
            )
            elapsed += perf_counter_ns() - start
            state = result.state
            m = len(result.innovation)
            innovations.append(
                Innovation(nis=result.nis, dimension=m, accepted=result.accepted)
            )
            if result.accepted:
                h = sensor.jacobian(nominal)
                if h is None:
                    h = _derivative(
                        lambda d, sensor=sensor, nominal=nominal: (
                            -sensor.residual(space.plus(nominal, d))
                        ),
                        n,
                    )
                rows.append(checked_matrix(h, m, n) @ transition)
        steps.append(_step(state, epoch.truth, seconds, innovations))
    if not steps:
        raise ValueError("expected at least one replay epoch")
    matrix = np.vstack(rows) if rows else np.empty((0, n))
    values = np.linalg.svd(matrix, compute_uv=False)
    if rank_rtol is None:
        rank_rtol = max(matrix.shape) * np.finfo(float).eps
    rank = int(np.count_nonzero(values > values[0] * rank_rtol)) if values.size else 0
    return Replay(
        final=state,
        steps=tuple(steps),
        observable_rank=rank,
        singular_values=tuple(float(x) for x in values),
        filter_seconds=elapsed / 1e9,
    )
