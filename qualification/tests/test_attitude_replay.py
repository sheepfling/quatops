"""Paired attitude replays with independent SciPy truth and tracker readings."""

from dataclasses import dataclass

import numpy as np
from numpy.random import default_rng
from scipy.spatial.transform import Rotation

from qualification import _imu_study as study
from quatops.python import hamilton
from quatops_estimation.inference import (
    AttitudeSpace,
    Estimate,
    Observation,
    ProcessModel,
)
from quatops_estimation.verification import Epoch, replay

_RATE = np.array([0.3, -0.4, 0.1])
_STD = 0.01


class _BodyRate(ProcessModel[hamilton.Quaternion, np.ndarray]):
    def propagate(
        self, point: hamilton.Quaternion, control: np.ndarray, dt: float
    ) -> hamilton.Quaternion:
        return hamilton.boxplus(point, dt * control, frame="body")


@dataclass(frozen=True, slots=True, kw_only=True)
class _Tracker(Observation[hamilton.Quaternion]):
    attitude: hamilton.Quaternion
    std: float

    def residual(self, point: hamilton.Quaternion) -> np.ndarray:
        return np.asarray(hamilton.boxminus(self.attitude, point, frame="body"))

    def jacobian(self, point: hamilton.Quaternion) -> np.ndarray:
        return np.eye(3)

    def noise(self, point: hamilton.Quaternion) -> np.ndarray:
        return np.eye(3) * self.std**2


@dataclass(frozen=True, slots=True, kw_only=True)
class _Scores:
    nees: study.Consistency
    nis: study.Consistency


def _ensemble(std: float) -> _Scores:
    rng = default_rng(41)
    nees: list[float] = []
    nis: list[float] = []
    for _ in range(64):
        prior = Estimate(
            space=AttitudeSpace(),
            point=hamilton.from_xyzw(
                Rotation.from_rotvec(0.02 * rng.normal(size=3)).as_quat()
            ),
            factor=0.02 * np.eye(3),
        )
        history: list[Epoch[hamilton.Quaternion, np.ndarray]] = []
        for k in range(1, 25):
            truth = Rotation.from_rotvec(_RATE * (k * 0.1))
            reading = truth * Rotation.from_rotvec(_STD * rng.normal(size=3))
            history.append(
                Epoch(
                    dt=0.1,
                    control=_RATE,
                    truth=hamilton.from_xyzw(truth.as_quat()),
                    measurements=(
                        _Tracker(
                            attitude=hamilton.from_xyzw(reading.as_quat()), std=std
                        ),
                    ),
                )
            )
        trace = replay(prior, history, model=_BodyRate())
        assert trace.observable_rank == 3
        terminal = trace.steps[-1]
        assert terminal.nees is not None
        nees.append(terminal.nees)
        nis.append(terminal.innovations[0].nis)
    return _Scores(nees=study.summary(nees, 3), nis=study.summary(nis, 3))


def test_paired_tracker_noise_calibration() -> None:
    calibrated = _ensemble(_STD)
    optimistic = _ensemble(_STD / 3)
    for metric in (calibrated.nees, calibrated.nis):
        assert metric.lower < metric.mean < metric.upper
    for metric in (optimistic.nees, optimistic.nis):
        assert metric.mean > metric.upper
