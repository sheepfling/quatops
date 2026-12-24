"""Independent constant-speed truth and posterior diagnostics."""

from dataclasses import dataclass, replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from quatops_estimation.inference import (
    Estimate,
    EuclideanSpace,
    Observation,
    ProcessModel,
)
from quatops_estimation.verification import Epoch, replay


class _Coast(ProcessModel[np.ndarray, None]):
    def propagate(self, point: np.ndarray, control: None, dt: float) -> np.ndarray:
        return np.array([point[0] + dt * point[1], point[1]])


@dataclass(frozen=True, slots=True, kw_only=True)
class _Position(Observation[np.ndarray]):
    value: float

    def residual(self, point: np.ndarray) -> np.ndarray:
        return np.array([self.value - point[0]])

    def noise(self, point: np.ndarray) -> np.ndarray:
        return np.array([[1.0]])


def _prior() -> Estimate[np.ndarray]:
    return Estimate(space=EuclideanSpace(), point=np.zeros(2), factor=np.eye(2))


def _epoch(t: float) -> Epoch[np.ndarray, None]:
    return Epoch(
        dt=0.5,
        control=None,
        truth=np.array([2 * t, 2.0]),
        measurements=(_Position(value=2 * t),),
    )


def test_replay_against_batch_regression() -> None:
    times = np.arange(0.5, 50.5, 0.5)
    result = replay(
        _prior(),
        (_epoch(t) for t in times),
        model=_Coast(),
        algorithm="ckf",
        update_algorithm="ukf",
    )
    design = np.column_stack([np.ones(len(times)), times])
    transport = np.array([[1, 50], [0, 1]])
    p = np.linalg.inv(np.eye(2) + design.T @ design)
    expected = transport @ p @ design.T @ (2 * times)
    covariance = transport @ p @ transport.T
    error = np.array([100.0, 2.0]) - expected
    last = result.steps[-1]
    assert_allclose(result.final.point, expected)
    assert_allclose(result.final.covariance, covariance)
    assert_allclose(last.error, error, atol=1e-10)
    assert last.nees == pytest.approx(error @ np.linalg.solve(covariance, error))
    assert last.covariance_condition == pytest.approx(np.linalg.cond(covariance))
    assert result.observable_rank == 2
    assert_allclose(result.singular_values, np.linalg.svd(design, compute_uv=False))
    assert result.steps[0].innovations[0].nis == pytest.approx(1 / 2.25)
    assert result.settled_at([0.01, 0.01]) == next(
        s.seconds for s in result.steps if max(map(abs, s.error)) <= 0.01
    )
    assert result.settled_at([0.0, 0.0]) is None
    with pytest.raises(ValueError):
        result.settled_at([1.0])


def test_dropout_and_rejection_remove_observability_rows() -> None:
    first = _epoch(0.5)
    gap = replace(_epoch(1.0), measurements=())
    last = replace(_epoch(1.5), measurements=(_Position(value=1e5),))
    result = replay(_prior(), [first, gap, last], model=_Coast(), max_nis=9)
    assert result.observable_rank == 1
    assert not result.steps[1].innovations
    assert not result.steps[2].innovations[0].accepted
    assert result.steps[2].innovations[0].nis > 9
    changed = replay(
        _prior(),
        [first, gap, replace(last, truth=np.zeros(2))],
        model=_Coast(),
        max_nis=9,
    )
    assert_allclose(changed.final.point, result.final.point)
    assert changed.steps[-1].nees != result.steps[-1].nees


def test_rank_deficient_prior_and_no_readings() -> None:
    prior = replace(_prior(), factor=np.diag([1.0, 0.0]))
    result = replay(prior, [replace(_epoch(0.5), measurements=())], model=_Coast())
    assert result.observable_rank == 0
    assert result.steps[0].nees is None
    assert result.steps[0].covariance_condition == float("inf")
    with pytest.raises(ValueError, match="epoch"):
        replay(prior, [], model=_Coast())


def test_weak_direction_and_settling_after_excursion() -> None:
    epochs = [replace(_epoch(0.5), dt=1e-6)] * 2
    assert replay(_prior(), epochs, model=_Coast()).observable_rank == 2
    assert replay(_prior(), epochs, model=_Coast(), rank_rtol=1e-4).observable_rank == 1
    prior = replace(_prior(), factor=np.diag([1.0, 1e-8]))
    zero = replace(_epoch(0.5), truth=np.zeros(2), measurements=())
    trace = replay(
        prior, [zero, replace(zero, truth=np.ones(2)), zero, zero], model=_Coast()
    )
    assert trace.settled_at([0.1, 0.1]) == 1.5
    assert trace.steps[-1].covariance_condition == pytest.approx(1e16)
    assert trace.steps[-1].nees == 0
