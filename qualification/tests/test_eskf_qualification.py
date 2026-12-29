"""Inertial navigation checks against independently simulated IMU increments."""

from dataclasses import replace

import numpy as np
import pytest
from imu_error_model import ImuConfig, ImuModel
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from qualification.eskf_qualification import Scenario, qualify
from quatops_estimation import eskf


def test_noise_free_accelerating_turn_uses_start_axes_and_gravity_once() -> None:
    imu = ImuModel(ImuConfig(), rng=np.random.default_rng(52))
    imu.measure(0.0, np.zeros(3), np.eye(3))
    state = eskf.State(
        position=(0, 0, 0),
        velocity=(0, 0, 0),
        attitude=(1, 0, 0, 0),
        accel_bias=(0, 0, 0),
        gyro_bias=(0, 0, 0),
        covariance=np.zeros((15, 15)),
    )
    acceleration = np.array([1.0, 2.0, -0.1])
    gravity = np.array([0.0, 0.0, -9.81])
    for t in (0.01, 0.07, 0.19, 0.4, 0.5, 0.71):
        truth = Rotation.from_euler("xyz", [0.5 * t, -t, 0.7 * t])
        sample = imu.measure(t, (acceleration - gravity) * t, truth.as_matrix())
        state = eskf.predict(
            state,
            accel=sample.acceleration,
            gyro=sample.angular_rate,
            gravity=gravity,
            dt=sample.dt,
            accel_std=0.0,
            gyro_std=0.0,
            accel_walk_std=0.0,
            gyro_walk_std=0.0,
        )
        assert_allclose(state.position, 0.5 * acceleration * t**2, atol=1e-13)
        assert_allclose(state.velocity, acceleration * t, atol=1e-13)
        w, x, y, z = state.attitude
        assert_allclose(
            Rotation.from_quat([x, y, z, w]).as_matrix(), truth.as_matrix(), atol=1e-13
        )


@pytest.mark.parametrize("method", ["sola", "van_loan"])
def test_seeded_inertial_consistency(method: eskf.Propagation) -> None:
    result = qualify(method=method, trials=50, seed=2027)
    assert result.nees.expected == 15
    for score in (result.nees, result.position_nis, result.velocity_nis):
        assert score.lower <= score.mean <= score.upper
    with pytest.raises(ValueError, match="trials"):
        qualify(trials=0)


def test_paired_outage_and_reacquisition() -> None:
    case = Scenario(seconds=12, outage_seconds=6, motion="ramp")
    free = qualify(scenario=case, trials=5, seed=2029)
    aided = qualify(scenario=replace(case, prior_std=0.1), trials=5, seed=2029)
    continuous = qualify(scenario=replace(case, outage_seconds=0), trials=5, seed=2029)
    assert [p.time_s for p in free.checkpoints] == [3, 9, 12]
    gap = free.checkpoints[1]
    assert gap.position_rmse_m > continuous.position_rmse_m
    assert gap.position_rmse_m > free.position_rmse_m
    assert gap.position_rmse_m > aided.checkpoints[1].position_rmse_m
    assert gap.position_rms_sigma_m > aided.checkpoints[1].position_rms_sigma_m
    assert free.checkpoints[-1].position_rmse_m == pytest.approx(free.position_rmse_m)


def test_outage_requires_reacquisition_and_finite_prior() -> None:
    with pytest.raises(ValueError, match="outage"):
        Scenario(seconds=10, outage_seconds=10)
    with pytest.raises(ValueError, match="prior"):
        Scenario(prior_std=np.nan)
