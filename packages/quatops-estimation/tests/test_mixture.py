"""Public IMM consumers with different local point types and dimensions."""

from dataclasses import dataclass, replace
from math import pi
from typing import get_type_hints

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from quatops.python import hamilton
from quatops_estimation.inference import (
    AttitudeSpace,
    Estimate,
    EuclideanSpace,
    Observation,
    Partition,
    ProcessModel,
)
from quatops_estimation.mixture import Bank, Hypothesis, Mode, shared_mode
from quatops_estimation.switching import FixedTransition


class _Hold[T](ProcessModel[T, None]):
    def propagate(self, point: T, control: None, dt: float) -> T:
        return point


@dataclass(frozen=True, kw_only=True)
class _Reading(Observation[np.ndarray]):
    value: float

    def residual(self, point: np.ndarray) -> np.ndarray:
        return np.array([self.value - point[0]])

    def noise(self, point: np.ndarray) -> np.ndarray:
        return np.eye(1)

    def jacobian(self, point: np.ndarray) -> np.ndarray:
        return np.eye(1, len(point))


def _reading(value: float) -> _Reading:
    return _Reading(value=value)


def _identity[T](state: Estimate[T]) -> Estimate[T]:
    return state


def _estimate(x: float) -> Estimate[np.ndarray]:
    return Estimate(space=EuclideanSpace(), point=np.array([x]), factor=np.ones((1, 1)))


def _enter(state: Estimate[np.ndarray]) -> Estimate[np.ndarray]:
    return Estimate(
        space=EuclideanSpace(),
        point=np.array([state.point[0], 0.0]),
        factor=np.diag([state.factor[0, 0], 2.0]),
    )


def _export(state: Estimate[np.ndarray]) -> Estimate[np.ndarray]:
    return Estimate(
        space=EuclideanSpace(), point=state.point[:1], factor=state.factor[:1, :1]
    )


class _Drift(ProcessModel[np.ndarray, None]):
    def propagate(self, point: np.ndarray, control: None, dt: float) -> np.ndarray:
        return np.array([point[0] + point[1] * dt, point[1]])

    def partition(self, point: np.ndarray) -> Partition:
        return Partition(nonlinear=(), linear=(1, 0))


def _bank() -> Bank[np.ndarray, None, float]:
    fixed = Mode(
        name="fixed",
        probability=0.75,
        state=_estimate(0.0),
        model=_Hold[np.ndarray](),
        export=_identity,
        enter=_identity,
        sensor=_reading,
        algorithm="ckf",
    )
    moving = Mode(
        name="moving",
        probability=0.25,
        state=Estimate(
            space=EuclideanSpace(),
            point=np.array([4.0, 2.0]),
            factor=np.array([[1.0, 0.0], [0.5, 1.0]]),
        ),
        model=_Drift(),
        export=_export,
        enter=_enter,
        sensor=_reading,
        algorithm="hybrid",
    )
    return Bank(modes=(fixed, moving))


def test_mixed_dimension_switch_and_joint_prior() -> None:
    prior = _bank()
    assert_allclose(prior.estimate().covariance, [[4.0]])
    post = prior.predict(transition=[[0.8, 0.2], [0.4, 0.6]], control=None, dt=1.0)
    fixed, moving = post.modes
    assert_allclose([fixed.probability, moving.probability], [0.7, 0.3])
    assert_allclose(fixed.common().point, [4 / 7])
    # Equal incoming weights. Entering gives x'=0 with variance 1+4.
    # Staying gives x'=6 with variance 1+1.25+2*0.5. Add between-mode spread.
    assert_allclose(moving.common().point, [3.0])
    assert_allclose(moving.common().covariance, [[0.5 * (5 + 3.25) + 9]])
    retained = prior.predict(transition=np.eye(2), control=None, dt=1.0)
    assert_allclose(retained.modes[1].common().point, [6.0])
    assert_allclose(retained.modes[1].common().covariance, [[3.25]])
    assert_allclose(prior.modes[1].common().point, [4.0])


def test_sensor_update_rejection_and_revival() -> None:
    prior = _bank()
    assert prior.update(100.0, max_nis=1.0) is prior
    result = prior.update(0.0)
    assert_allclose(result.modes[0].probability, 3 / (3 + np.exp(-4)))
    assert_allclose(result.modes[1].common().point, [2.0])
    rejected = prior.update(0.0, max_nis=1.0)
    assert rejected.modes[1].probability == 0.0
    revived = rejected.predict(
        transition=[[0.9, 0.1], [0.0, 1.0]], dt=1.0, control=None
    )
    assert_allclose(revived.modes[1].probability, 0.1)
    assert_allclose(revived.modes[1].common().covariance, [[4.5]])


def test_shared_mode_with_independent_noise() -> None:
    a = shared_mode(
        name="still",
        probability=0.5,
        state=_estimate(0.0),
        model=_Hold[np.ndarray](),
        algorithm="ckf",
    )
    b = replace(a, name="noisy", noise=lambda x, u, dt: np.eye(1) * dt)
    bank = Bank(modes=(a, b)).predict(transition=np.eye(2), dt=2.0, control=None)
    result = bank.update(_reading(0.0))
    assert_allclose(result.modes[0].probability, np.sqrt(2) / (1 + np.sqrt(2)))


def _yaw(state: Estimate[hamilton.Quaternion]) -> Estimate[np.ndarray]:
    return Estimate(
        space=EuclideanSpace(),
        point=np.array([hamilton.to_rotvec(state.point)[2]]),
        factor=np.array([[np.sqrt(state.covariance[2, 2])]]),
    )


def _pose(state: Estimate[np.ndarray]) -> Estimate[hamilton.Quaternion]:
    return Estimate(
        space=AttitudeSpace(),
        point=hamilton.from_rotvec((0.0, 0.0, state.point[0])),
        factor=np.diag([0.2, 0.1, state.factor[0, 0]]),
    )


@dataclass(frozen=True, kw_only=True)
class _Heading(Observation[hamilton.Quaternion]):
    value: float

    def residual(self, point: hamilton.Quaternion) -> np.ndarray:
        return np.array([self.value - hamilton.to_rotvec(point)[2]])

    def noise(self, point: hamilton.Quaternion) -> np.ndarray:
        return np.eye(1)


def _heading(value: float) -> _Heading:
    return _Heading(value=value)


def test_orientation_and_scalar_heading_switch() -> None:
    a = Mode(
        name="heading",
        probability=0.5,
        state=_estimate(0.3),
        model=_Hold[np.ndarray](),
        export=_identity,
        enter=_identity,
        sensor=_reading,
    )
    b = Mode(
        name="pose",
        probability=0.5,
        state=_pose(_estimate(-0.1)),
        model=_Hold[hamilton.Quaternion](),
        export=_yaw,
        enter=_pose,
        sensor=_heading,
    )
    bank: Bank[np.ndarray, None, float] = Bank(modes=(a, b))
    switched = bank.predict(transition=[[0, 1], [1, 0]], dt=0.1, control=None)
    assert_allclose([m.common().point[0] for m in switched.modes], [-0.1, 0.3])
    assert_allclose(switched.update(0.1).estimate().point, [0.1], atol=1e-10)


def test_rotation_transport_and_cut() -> None:
    a = shared_mode(
        name="a",
        probability=0.5,
        state=_pose(_estimate(pi - 0.2)),
        model=_Hold[hamilton.Quaternion](),
    )
    b = replace(a, name="b", state=_pose(_estimate(-pi + 0.2)))
    result = Bank(modes=(a, b)).estimate()
    assert_allclose(abs(result.point[3]), 1.0)
    assert_allclose(result.covariance[2, 2], 1.04)
    # Differentiate Log(mean^-1 * sample * Exp(dx)) with SciPy.
    expected = np.zeros((3, 3))
    for yaw in (-0.2, 0.2):
        r = Rotation.from_rotvec([0, 0, yaw])

        def error(d: np.ndarray, rotation: Rotation = r) -> np.ndarray:
            return (rotation * Rotation.from_rotvec(d)).as_rotvec()

        j = np.column_stack([(error(d) - error(-d)) / 2e-5 for d in np.eye(3) * 1e-5])
        expected += 0.5 * (j @ a.state.covariance @ j.T + np.diag([0.0, 0.0, 0.04]))
    assert_allclose(result.covariance, expected, atol=1e-10)
    with pytest.raises(ValueError, match="ambiguous"):
        Bank(modes=(a, replace(b, state=_pose(_estimate(-0.2))))).estimate()


def test_incompatible_entry_and_invalid_transition() -> None:
    a = Mode(
        name="a",
        probability=0.5,
        state=_estimate(0.0),
        model=_Hold[np.ndarray](),
        export=_identity,
        enter=_enter,
        sensor=_reading,
    )
    bank = Bank(modes=(a, replace(a, name="b")))
    with pytest.raises(ValueError, match="dimension"):
        bank.predict(transition=np.full((2, 2), 0.5), dt=0.1, control=None)
    with pytest.raises(ValueError, match="transition"):
        bank.predict(transition=[[1, 0], [0, np.nan]], dt=0.1, control=None)


class _Pair(Observation[np.ndarray]):
    def residual(self, point: np.ndarray) -> np.ndarray:
        return np.repeat(point[0], 2)

    def noise(self, point: np.ndarray) -> np.ndarray:
        return np.eye(2)


def test_likelihoods_require_same_dimension() -> None:
    a = Mode(
        name="a",
        probability=0.5,
        state=_estimate(0.0),
        model=_Hold[np.ndarray](),
        export=_identity,
        enter=_identity,
        sensor=_reading,
    )
    b = replace(a, name="b", sensor=lambda value: _Pair())
    with pytest.raises(ValueError, match="measurement dimensions"):
        Bank(modes=(a, b)).update(0.0)


def test_shared_projection_and_public_annotations() -> None:
    assert "incoming" in get_type_hints(Hypothesis.advance)
    calls: list[float] = []

    def export(state: Estimate[np.ndarray]) -> Estimate[np.ndarray]:
        calls.append(float(state.point[0]))
        return state

    a = Mode(
        name="a",
        probability=1.0,
        state=_estimate(2.0),
        model=_Hold[np.ndarray](),
        export=export,
        enter=_identity,
        sensor=_reading,
    )
    bank = Bank(
        modes=(
            a,
            replace(a, name="b", probability=0.0),
            replace(a, name="c", probability=0.0),
        )
    )
    bank.predict(transition=np.eye(3), control=None, dt=1.0)
    assert calls == []
    bank.predict(transition=np.ones((3, 3)) / 3, control=None, dt=1.0)
    assert calls == [2.0]


def test_named_switching_on_generic_bank() -> None:
    a = shared_mode(
        name="hold", probability=1.0, state=_estimate(1.0), model=_Hold[np.ndarray]()
    )
    b = replace(a, name="other", probability=0.0)
    law = FixedTransition(
        names=("other", "hold"), probabilities=np.array([[1.0, 0.0], [0.75, 0.25]])
    )
    bank = Bank(modes=(a, b), switching=law)
    result = bank.predict(dt=0.5, control=None)
    assert result.dominant.name == "other"
    assert result.dominant.probability == pytest.approx(0.75)
    assert result.switching is law


def test_concentrating_all_probability_on_one_mode() -> None:
    bank = _bank()
    bank = replace(
        bank,
        modes=(
            replace(bank.modes[0], probability=0.7082358893315694),
            replace(bank.modes[1], probability=0.2917641106684307),
        ),
    )
    result = bank.predict(transition=[[1, 0], [1, 0]], control=None, dt=1.0)
    assert result.modes[0].probability == pytest.approx(1.0)
    assert result.modes[1].probability == 0.0
    assert_allclose(result.estimate().point, [4.0 * bank.modes[1].probability])
