"""External model author workflows and deliberately defective contracts."""

from dataclasses import dataclass

import numpy as np
import pytest

from quatops_estimation.inference import (
    AttitudeSpace,
    Estimate,
    EuclideanSpace,
    NoiseFactor,
    Observation,
    Partition,
    ProcessModel,
    Rule,
)
from quatops_estimation.verification import (
    Settings,
    verify_observation,
    verify_process,
    verify_space,
)


def _prior() -> Estimate[np.ndarray]:
    return Estimate(
        space=EuclideanSpace(),
        point=np.zeros(3),
        factor=np.array([[0.3, 0, 0], [0.1, 0.2, 0], [0.05, 0.04, 0.1]]),
    )


@dataclass(frozen=True, kw_only=True)
class _Reading(Observation[np.ndarray]):
    sign: float = 1
    variance: float = 0.5

    def residual(self, point: np.ndarray) -> np.ndarray:
        return np.array([2 - point[0] + point[2]])

    def noise(self, point: np.ndarray) -> np.ndarray:
        return np.array([[self.variance]])

    def jacobian(self, point: np.ndarray) -> np.ndarray:
        return self.sign * np.array([[1.0, 0.0, -1.0]])

    def partition(self, point: np.ndarray) -> Partition:
        return Partition(nonlinear=(), linear=(2, 0))

    def linear_response(self, point: np.ndarray, directions: np.ndarray) -> np.ndarray:
        return self.jacobian(point) @ directions


@pytest.mark.parametrize("algorithm", ["ekf", "ckf", "ukf", "hybrid"])
def test_correlated_observation(algorithm: Rule) -> None:
    report = verify_observation(_prior(), _Reading(), algorithm=algorithm)
    report.assert_valid()
    assert report == verify_observation(_prior(), _Reading(), algorithm=algorithm)


def test_sign_error_despite_correct_variance() -> None:
    report = verify_observation(_prior(), _Reading(sign=-1))
    assert {c.name for c in report.checks if not c.passed} == {
        "jacobian",
        "partition.linear_response",
    }
    with pytest.raises(AssertionError, match="jacobian"):
        report.assert_valid()


class _Curve(ProcessModel[np.ndarray, None]):
    def propagate(self, point: np.ndarray, control: None, dt: float) -> np.ndarray:
        return np.array([point[0] ** 2, point[1], point[2]])

    def partition(self, point: np.ndarray) -> Partition:
        return Partition(nonlinear=(), linear=(0, 1))


def test_bad_partition_even_without_excitation() -> None:
    prior = Estimate(space=EuclideanSpace(), point=np.zeros(3), factor=np.zeros((3, 3)))
    report = verify_process(prior, model=_Curve(), control=None, dt=1)
    assert {c.name for c in report.checks if not c.passed} == {
        "partition.affine",
        "partition.invariant",
    }


def test_sampling_detects_ekf_curvature() -> None:
    report = verify_process(
        _prior(),
        model=_Curve(),
        control=None,
        dt=1,
        noise=lambda p, u, t: NoiseFactor(columns=np.ones((3, 1))),
    )
    failures = {c.name for c in report.checks if not c.passed}
    assert {"sampling.mean", "sampling.covariance"} <= failures


def test_noise_contracts() -> None:
    with pytest.raises(ValueError, match="positive"):
        verify_observation(_prior(), _Reading(variance=0))
    with pytest.raises(ValueError, match="positive"):
        verify_process(
            _prior(),
            model=_Curve(),
            control=None,
            dt=1,
            noise=lambda p, u, t: -np.eye(3),
        )


class _BrokenSpace(EuclideanSpace):
    def plus(self, point: np.ndarray, delta: np.ndarray) -> np.ndarray:
        return point + 2 * delta


def test_geometry() -> None:
    verify_space(
        Estimate(space=AttitudeSpace(), point=(1.0, 0.0, 0.0, 0.0), factor=np.eye(3))
    ).assert_valid()
    report = verify_space(
        Estimate(space=_BrokenSpace(), point=np.zeros(2), factor=np.eye(2))
    )
    assert {c.name for c in report.checks if not c.passed} == {
        "space.roundtrip",
        "space.reset",
    }


def test_settings() -> None:
    with pytest.raises(ValueError):
        Settings(samples=1)
    with pytest.raises(ValueError):
        Settings(atol=float("nan"))
