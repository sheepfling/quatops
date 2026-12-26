"""Paired flight regressions for the IMU-driven navigation bank."""

from dataclasses import replace
from itertools import islice

import numpy as np
import pytest

from qualification import friendship_bank as study
from qualification._preintegration import Integration
from qualification.friendship import Phase
from qualification.friendship_imu import Mission, samples
from quatops.python import hamilton
from quatops_estimation.filtering import MotionAlgorithm


@pytest.mark.parametrize("profile_noise", [False, True])
def test_complete_imm_flight(profile_noise: bool) -> None:
    report = study.run(Mission(), profile_noise=profile_noise)
    assert report.profile_noise is profile_noise
    assert [s.phase for s in report.scores] == list(Phase)
    assert sum(s.samples for s in report.scores) == 72725
    assert sum(s.fixes for s in report.scores) == 7272 - 60
    assert sum(s.stars for s in report.scores) == 3636 - 15
    assert report.scores[-1].altitude_m == pytest.approx(0.0, abs=1e-5)
    assert not report.premature_canopy
    assert report.ignition_s == report.cutoff_s == 1.0
    assert report.drag_s is not None and 0 < report.drag_s < 1200
    assert report.deployment_s == 0.5
    for s in report.scores:
        assert s.position_m < 2
        assert s.velocity_m_s < 0.25
        assert s.attitude_deg < (0.12 if profile_noise else 0.5)
        assert s.acceleration_m_s2 < (0.05 if profile_noise else 0.1)
        assert s.pv_nis is not None and s.pv_nis >= 0
        assert s.pv_nees >= 0 and s.attitude_nees >= 0


@pytest.mark.parametrize("algorithm", ["ekf", "ckf", "ukf", "hybrid"])
@pytest.mark.parametrize("profile_noise", [False, True])
def test_launch_predictions(algorithm: MotionAlgorithm, profile_noise: bool) -> None:
    mission = Mission()
    batch = list(islice(samples(mission), mission.hz))
    bank = study._initial(mission, algorithm, False, profile_noise)
    block = study._Block(
        start=bank.estimate(),
        integration=Integration(profile=mission.profile) if profile_noise else None,
    )
    for sample in batch:
        block.add(sample)
    model = block.model()
    normal = study._advance(bank, block, batch[-1], model)
    root = study._advance(
        study._initial(mission, algorithm, True, profile_noise), block, batch[-1], model
    )
    for prediction in [normal, root]:
        assert prediction.dominant.name == Phase.ASCENT
        assert prediction.dominant.algorithm == algorithm
    np.testing.assert_allclose(
        root.estimate().covariance, normal.estimate().covariance, atol=1e-9
    )
    np.testing.assert_allclose(
        root.estimate().velocity, normal.estimate().velocity, atol=1e-8
    )


def test_body_drag_jacobian() -> None:
    bank = study._initial(Mission(), "ekf", False)
    capsule = next(m for m in bank.modes if m.state_group == Phase.ENTRY)
    state = replace(
        capsule.state,
        position=(6381000.0, 0.0, 0.0),
        velocity=(-85.0, 485.0, 2.0),
        attitude=hamilton.from_rotvec([0.2, 0.3, -0.8]),
    )
    reading = study._AirReading(reading=np.zeros(3), covariance=np.eye(3))
    jac = reading.jacobian(state)
    for i in range(state.dimension):
        delta = np.eye(state.dimension)[i] * (0.01 if i < 3 else 1e-6)
        derivative = (
            reading.residual(state.plus(-delta)) - reading.residual(state.plus(delta))
        ) / (2 * delta[i])
        np.testing.assert_allclose(jac[:, i], derivative, rtol=1e-5, atol=1e-7)


def test_noiseless_profile_requires_fixed_observation_noise() -> None:
    with pytest.raises(ValueError, match="nonzero accelerometer"):
        study.run(Mission(profile="ideal"), profile_noise=True)
