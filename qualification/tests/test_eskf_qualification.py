"""Inertial navigation checks against independently simulated IMU increments."""

import numpy as np
import pytest
from imu_error_model import ImuConfig, ImuModel
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from qualification.eskf_qualification import qualify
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
