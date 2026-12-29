"""Paired trial selection, terminal consistency and divergence accounting."""

from dataclasses import dataclass, replace

import numpy as np
import pytest
from numpy.random import Generator

from quatops_estimation.ensemble import Trial, compare, summary
from quatops_estimation.inference import (
    Estimate,
    EuclideanSpace,
    Observation,
    Partition,
    ProcessModel,
)
from quatops_estimation.verification import Epoch


class _Drift(ProcessModel[np.ndarray, None]):
    def propagate(self, point: np.ndarray, control: None, dt: float) -> np.ndarray:
        x, b = point
        return np.array([x + dt * (b - x**2), b])

    def partition(self, point: np.ndarray) -> Partition:
        return Partition(nonlinear=(0,), linear=(1,))


@dataclass(frozen=True, slots=True, kw_only=True)
class _Read(Observation[np.ndarray]):
    value: float

    def residual(self, point: np.ndarray) -> np.ndarray:
        return np.array([self.value - point[0]])

    def noise(self, point: np.ndarray) -> np.ndarray:
        return np.eye(1)

    def partition(self, point: np.ndarray) -> Partition:
        return Partition(nonlinear=(), linear=(0,))


def _generate(rng: Generator) -> Trial[np.ndarray, None]:
    prior = Estimate(space=EuclideanSpace(), point=np.zeros(2), factor=np.eye(2) * 0.1)
    return Trial(
        prior=prior,
        epochs=[
            Epoch(dt=0.1, control=None, truth=np.array([rng.normal(), 0.0])),
            Epoch(
                dt=0.1,
                control=None,
                truth=np.zeros(2),
                measurements=(_Read(value=0.0), _Read(value=10.0)),
            ),
        ],
    )


def test_paired_rules_and_indexed_retry() -> None:
    draws: list[float] = []

    def capture(rng: Generator) -> Trial[np.ndarray, None]:
        trial = _generate(rng)
        draws.append(float(trial.epochs[0].truth[0]))
        return trial

    results = compare(
        capture,
        model=_Drift(),
        trials=20,
        first_trial=5,
        limits=[0.5, 0.5],
        max_nis=9.0,
    )
    assert len(draws) == 20
    failures = tuple(i for i, x in enumerate(draws, 5) if abs(x) > 0.5)
    assert 0 < len(failures) < 20
    assert [r.algorithm for r in results] == ["ekf", "ckf", "ukf", "hybrid"]
    for r in results:
        assert r.update_algorithm == r.algorithm
        assert r.diverged_trials == failures
        assert r.divergence_rate == len(failures) / 20
        assert r.divergence_lower < r.divergence_rate < r.divergence_upper
        assert r.nees is not None and r.nees.expected == 2
        assert r.nis[0].mean < 0.01 and r.nis[1].mean > 90
        assert r.median_filter_seconds > 0
    first = failures[0]
    retry = compare(
        capture,
        model=_Drift(),
        trials=1,
        first_trial=first,
        limits=[0.5, 0.5],
        algorithms=["hybrid"],
        max_nis=9.0,
    )[0]
    assert draws[-1] == draws[first - 5]
    assert retry.diverged_trials == (first,)
    assert retry.divergence_upper == 1
    assert retry.divergence_lower == pytest.approx(0.025)


def test_no_terminal_sensor_and_singular_factor() -> None:
    def generate(rng: Generator) -> Trial[np.ndarray, None]:
        trial = _generate(rng)
        return Trial(
            prior=replace(trial.prior, factor=np.zeros((2, 2))), epochs=trial.epochs[:1]
        )

    r = compare(
        generate, model=_Drift(), trials=10, limits=[100.0, 100.0], algorithms=["ekf"]
    )[0]
    assert r.nees is None and not r.nis
    assert r.divergence_rate == r.divergence_lower == 0
    assert r.divergence_upper == pytest.approx(1 - 0.025**0.1)


def test_refuse_incomparable_or_invalid_trials() -> None:
    count = 0

    def generate(rng: Generator) -> Trial[np.ndarray, None]:
        nonlocal count
        count += 1
        trial = _generate(rng)
        return replace(trial, epochs=trial.epochs[:count])

    with pytest.raises(ValueError, match="terminal sensor"):
        compare(generate, model=_Drift(), trials=2, limits=[1.0, 1.0])
    with pytest.raises(ValueError, match="limit") as failure:
        compare(
            _generate, model=_Drift(), trials=2, seed=12, first_trial=4, limits=[1.0]
        )
    assert "seed=12, first_trial=4" in failure.value.__notes__[0]
    with pytest.raises(ValueError, match="distinct"):
        compare(
            _generate,
            model=_Drift(),
            trials=2,
            limits=[1.0, 1.0],
            algorithms=["ekf", "ekf"],
        )
    with pytest.raises(ValueError):
        summary([float("nan")], 1)
