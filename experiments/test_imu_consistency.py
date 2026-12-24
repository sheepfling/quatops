"""Opt-in integration and reference tests for the IMU consistency study."""

import numpy as np
import pytest
from imu_error_model import AxisConfig, ImuConfig, ImuModel
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from experiments import imu_consistency as study


def test_initial_sample_and_rotating_interval_use_start_axes() -> None:
    model = ImuModel(ImuConfig(), rng=np.random.default_rng(3))
    start = Rotation.from_euler("x", 90, degrees=True)
    end = start * Rotation.from_rotvec([0.0, 0.0, 0.1])
    baseline = model.measure(2.0, np.zeros(3), start.as_matrix())
    assert baseline.dt == 0.0
    assert_allclose(baseline.delta_theta, 0.0)
    assert_allclose(baseline.delta_v, 0.0)
    sample = model.measure(2.25, np.array([0.0, 0.0, 2.0]), end.as_matrix())
    assert sample.dt == 0.25
    assert_allclose(sample.angular_rate, [0.0, 0.0, 0.4], atol=1e-12)
    assert_allclose(sample.acceleration, [0.0, 8.0, 0.0], atol=1e-12)


def test_checkpoint_bias_includes_the_walk_used_in_this_interval() -> None:
    config = ImuConfig(gyroscope=AxisConfig(turn_on_bias_std=0.02, bias_std=0.003))
    model = ImuModel(config, rng=np.random.default_rng(13))
    model.measure(0.0, np.zeros(3), np.eye(3))
    sample = model.measure(0.1, np.zeros(3), np.eye(3))
    checkpoint = model.snapshot()
    assert np.linalg.norm(checkpoint.gyroscope_bias) > 0
    assert_allclose(
        sample.angular_rate,
        np.asarray(checkpoint.gyroscope_turn_on_bias) + checkpoint.gyroscope_bias,
    )


def test_zero_rate_continuous_covariance_has_integrated_bias_blocks() -> None:
    t = 0.7
    p = study._continuous_covariance(np.zeros(3), t, np.zeros((6, 6)))
    walk = study._BIAS_WALK**2
    assert_allclose(
        p[:3, :3], np.eye(3) * (study._GYRO_DENSITY**2 * t + walk * t**3 / 3)
    )
    assert_allclose(p[:3, 3:], -np.eye(3) * walk * t**2 / 2)
    assert_allclose(p[3:, 3:], np.eye(3) * walk * t)
    assert_allclose(p, p.T, atol=1e-18)


def test_finer_prediction_converges_to_continuous_reference() -> None:
    results = study.compare_covariance()
    assert [entry.dt for entry in results] == [0.1, 0.02, 0.01, 0.005]
    assert all(
        0 < b.relative_error < a.relative_error for a, b in zip(results, results[1:])
    )
    assert results[-1].relative_error < 0.0004


def test_scores_use_covariance_and_independent_trial_count() -> None:
    assert study._score(np.array([2.0, 3.0]), np.diag([4.0, 9.0])) == pytest.approx(2.0)
    interval = study._summary([3.0] * 100, 3)
    assert interval.mean == interval.expected == 3
    assert interval.lower == pytest.approx(2.539123)
    assert interval.upper == pytest.approx(3.498745)


def test_seed_replay_and_ensemble_scale() -> None:
    report = study.run(seed=100, trials=32, steps=25)
    assert report == study.run(seed=100, trials=32, steps=25)
    assert report.nees != study.run(seed=101, trials=32, steps=25).nees
    # Smoke checks only. A correct filter can miss a 95% interval.
    assert 2 < report.nees.mean < 12
    assert 1 < report.accel_nis.mean < 7
    assert 0 < report.attitude_rmse_rad < 0.02
    assert 0 < report.bias_rmse_rad_s < 0.03


def test_reject_empty_ensembles() -> None:
    with pytest.raises(ValueError):
        study.run(trials=0)
    with pytest.raises(ValueError):
        study.run(steps=0)
