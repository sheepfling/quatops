"""External consumers of model-defined geometry, uncertainty and Davis partitions."""

from dataclasses import dataclass
from math import pi

import numpy as np
import pytest
from numpy.testing import assert_allclose

from quatops.python import hamilton
from quatops_estimation.inference import (
    AttitudeSpace,
    ContinuousNoise,
    Estimate,
    EuclideanSpace,
    NoiseFactor,
    Observation,
    Partition,
    ProcessModel,
    Rule,
    StateSpace,
    predict,
    project,
    update,
)


class _Rate(ProcessModel[hamilton.Quaternion, float]):
    def propagate(
        self, point: hamilton.Quaternion, control: float, dt: float
    ) -> hamilton.Quaternion:
        return hamilton.boxplus(point, (0.0, 0.0, control * dt), frame="body")

    def partition(self, point: hamilton.Quaternion) -> Partition:
        return Partition(nonlinear=(0, 1, 2))


@pytest.mark.parametrize("algorithm", ["ekf", "ckf", "ukf", "hybrid"])
def test_orientation_only(algorithm: Rule) -> None:
    prior = Estimate.from_covariance(
        space=AttitudeSpace(),
        point=(1.0, 0.0, 0.0, 0.0),
        matrix=np.diag([0.01, 0.02, 0.03]),
    )
    result = predict(prior, model=_Rate(), control=pi, dt=0.5, algorithm=algorithm)
    assert_allclose(hamilton.rotate(result.point, (1, 0, 0)), [0, 1, 0], atol=1e-12)
    assert_allclose(result.covariance, np.diag([0.02, 0.01, 0.03]), atol=1e-10)


@dataclass(frozen=True, slots=True, kw_only=True)
class _Rotor:
    speed: float
    rotation: hamilton.Quaternion
    drift: float


class _RotorSpace(StateSpace[_Rotor]):
    def plus(self, point: _Rotor, delta: np.ndarray) -> _Rotor:
        return _Rotor(
            speed=point.speed + delta[0],
            rotation=AttitudeSpace().plus(point.rotation, delta[1:4]),
            drift=point.drift + delta[4],
        )

    def minus(self, point: _Rotor, reference: _Rotor) -> np.ndarray:
        return np.array(
            [
                point.speed - reference.speed,
                *AttitudeSpace().minus(point.rotation, reference.rotation),
                point.drift - reference.drift,
            ]
        )

    def reset(self, point: _Rotor, delta: np.ndarray) -> np.ndarray:
        j = np.eye(5)
        j[1:4, 1:4] = AttitudeSpace().reset(point.rotation, delta[1:4])
        return j


class _Spin(ProcessModel[_Rotor, float]):
    def propagate(self, point: _Rotor, control: float, dt: float) -> _Rotor:
        return _Rotor(
            speed=point.speed + control * dt,
            rotation=hamilton.boxplus(
                point.rotation, (point.speed * dt, 0.0, 0.0), frame="body"
            ),
            drift=point.drift,
        )

    def partition(self, point: _Rotor) -> Partition:
        return Partition(nonlinear=(1, 2, 3, 0), linear=(4,))


class _Tachometer(Observation[_Rotor]):
    def residual(self, point: _Rotor) -> np.ndarray:
        return np.array([3 - point.speed - point.drift])

    def noise(self, point: _Rotor) -> np.ndarray:
        return np.array([[point.speed**2 / 4]])

    def partition(self, point: _Rotor) -> Partition:
        return Partition(nonlinear=(4,), linear=(0,))


def test_arbitrary_state_and_control_noise() -> None:
    base = _Rotor(speed=1.0, rotation=(1.0, 0.0, 0.0, 0.0), drift=0.0)
    prior = Estimate(
        space=_RotorSpace(), point=base, factor=np.diag([0.2, 0.0, 0.0, 0.0, 0.1])
    )
    calls: list[float] = []

    def noise(point: _Rotor, control: float, dt: float) -> NoiseFactor:
        calls.append(point.speed)
        return NoiseFactor(
            columns=np.array([[point.speed * control * dt], [0.0], [0.0], [0.0], [0.5]])
        )

    predicted = predict(
        prior, model=_Spin(), control=2.0, dt=0.5, noise=noise, algorithm="hybrid"
    )
    assert calls == [1.0]
    assert_allclose(predicted.point.speed, 2)
    assert_allclose(predicted.covariance[0], [1.04, 0.02, 0, 0, 0.5], atol=1e-14)
    post = update(predicted, _Tachometer(), algorithm="hybrid")
    assert_allclose(post.innovation_covariance, [[3.3]])
    assert_allclose(post.state.point.speed, 2 + 1.54 / 3.3)
    assert_allclose(
        hamilton.to_rotvec(post.state.point.rotation),
        [0.5 + 0.02 / 3.3, 0, 0],
        atol=1e-14,
    )
    assert update(predicted, _Tachometer(), max_nis=0).state is predicted


class _Product(ProcessModel[np.ndarray, None]):
    def __init__(self) -> None:
        self.calls = 0

    def propagate(self, point: np.ndarray, control: None, dt: float) -> np.ndarray:
        self.calls += 1
        return np.array([point[0] * point[1], point[1]])

    def partition(self, point: np.ndarray) -> Partition:
        return Partition(nonlinear=(1,), linear=(0,))

    def linear_response(
        self,
        point: np.ndarray,
        control: None,
        dt: float,
        reference: np.ndarray,
        directions: np.ndarray,
    ) -> np.ndarray:
        return np.diag([point[1], 1.0]) @ directions


def test_conditional_slope_and_projection() -> None:
    prior = Estimate(
        space=EuclideanSpace(), point=np.array([2.0, 3.0]), factor=np.diag([0.5, 1.0])
    )
    model = _Product()
    result = predict(prior, model=model, control=None, dt=1.0, algorithm="hybrid")
    assert model.calls == 2
    assert_allclose(result.point, [6, 3])
    # Var(XY) = Var(X) E[Y²] + E[X]² Var(Y).
    assert_allclose(result.covariance, [[6.5, 2], [2, 1]])
    out = project(
        prior,
        function=lambda x: np.array([x[0] * x[1], x[1], x[1]]),
        space=EuclideanSpace(),
        partition=model.partition(prior.point),
        algorithm="hybrid",
    )
    assert_allclose(out.covariance, [[6.5, 2, 2], [2, 1, 1], [2, 1, 1]])


def test_continuous_noise_and_invalid_partitions() -> None:
    noise = ContinuousNoise(
        dynamics=np.array([[0.0, 1.0], [0.0, 0.0]]),
        driver=np.array([[0.0], [1.0]]),
        density=np.array([[3.0]]),
    )
    assert_allclose(noise.discrete(2.0), [[8, 6], [6, 6]])
    prior = Estimate(space=EuclideanSpace(), point=np.ones(2), factor=np.eye(2))
    for axes in (
        Partition(nonlinear=(0,), linear=(0,)),
        Partition(nonlinear=(2,)),
        None,
    ):
        with pytest.raises(ValueError):
            project(
                prior,
                function=lambda x: x,
                space=EuclideanSpace(),
                algorithm="hybrid",
                partition=axes,
            )
    with pytest.raises(ValueError):
        predict(
            prior,
            model=_Product(),
            control=None,
            dt=1.0,
            noise=lambda x, u, t: np.eye(3),
        )


class _Drive(ProcessModel[np.ndarray, float]):
    def propagate(self, point: np.ndarray, control: float, dt: float) -> np.ndarray:
        return point + dt * np.array([point[1], control])

    def partition(self, point: np.ndarray) -> Partition:
        return Partition(nonlinear=(), linear=(1, 0))

    def jacobian(self, point: np.ndarray, control: float, dt: float) -> np.ndarray:
        return np.array([[1.0, dt], [0.0, 1.0]])


@pytest.mark.parametrize("algorithm", ["ekf", "ckf", "ukf", "hybrid"])
def test_equivalent_noise_contracts(algorithm: Rule) -> None:
    state = Estimate(
        space=EuclideanSpace(),
        point=np.ones(2),
        factor=np.array([[1.0, 0.0], [0.25, 0.5]]),
    )
    f = np.array([[0.0, 1.0], [0.0, 0.0]])
    q = np.array([[8.0, 6.0], [6.0, 6.0]])
    phi = np.eye(2) + 2 * f
    for noise in (
        ContinuousNoise(dynamics=f, driver=np.eye(2)[:, 1:], density=np.array([[3.0]])),
        q,
        NoiseFactor(columns=np.linalg.cholesky(q)),
    ):

        def law(
            point: np.ndarray,
            control: float,
            dt: float,
            value: np.ndarray | NoiseFactor | ContinuousNoise = noise,
        ) -> np.ndarray | NoiseFactor | ContinuousNoise:
            return value

        post = predict(
            state, model=_Drive(), dt=2.0, control=-1.0, noise=law, algorithm=algorithm
        )
        assert_allclose(post.covariance, phi @ state.covariance @ phi.T + q)
        assert_allclose(post.point, [3.0, -1.0])


class _Power(Observation[np.ndarray]):
    def partition(self, point: np.ndarray) -> Partition:
        return Partition(nonlinear=(1,), linear=(0,))

    def residual(self, point: np.ndarray) -> np.ndarray:
        return np.array([7.0 - point[0] * point[1]])

    def noise(self, point: np.ndarray) -> NoiseFactor:
        return NoiseFactor(columns=np.array([[0.5]]))

    def linear_response(self, point: np.ndarray, directions: np.ndarray) -> np.ndarray:
        return point[1] * directions[:1]


def test_conditional_update_retains_invariant_correlations() -> None:
    prior = Estimate(
        space=EuclideanSpace(),
        point=np.array([2.0, 3.0, 0.0]),
        factor=np.array([[0.5, 0, 0], [0, 1, 0], [0.5, 0.5, 1]]),
    )
    result = update(prior, _Power(), algorithm="hybrid")
    cross = np.array([0.75, 2.0, 1.75])
    assert_allclose(result.state.point, prior.point + cross / 6.75)
    assert_allclose(
        result.state.covariance, prior.covariance - np.outer(cross, cross) / 6.75
    )
    assert_allclose(result.nis, 1 / 6.75)


def test_numerical_ekf_keeps_large_and_small_coordinate_uncertainty() -> None:
    space = EuclideanSpace()
    prior = Estimate(
        space=space, point=np.array([1e12, -1e12, 0.0]), factor=np.diag([1.0, 2.0, 0.5])
    )
    identity = project(prior, function=lambda x: x, space=space)
    assert_allclose(identity.covariance, prior.covariance, rtol=1e-9)

    class Drift(ProcessModel[np.ndarray, None]):
        def propagate(self, point: np.ndarray, control: None, dt: float) -> np.ndarray:
            return np.array([point[0], point[1], np.sin(point[2])])

    predicted = predict(prior, model=Drift(), control=None, dt=1.0)
    assert_allclose(predicted.covariance, prior.covariance, rtol=1e-9)

    class Position(Observation[np.ndarray]):
        def residual(self, point: np.ndarray) -> np.ndarray:
            return np.array([1e12 + 2 - point[0]])

        def noise(self, point: np.ndarray) -> np.ndarray:
            return np.eye(1)

    corrected = update(prior, Position()).state
    assert corrected.point[0] == 1e12 + 1
    assert_allclose(corrected.covariance, np.diag([0.5, 4.0, 0.25]), rtol=1e-9)
