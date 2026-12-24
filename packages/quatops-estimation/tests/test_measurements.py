"""Independent checks of spacecraft attitude and Cartesian navigation aiding."""

from dataclasses import replace
from math import sqrt
from typing import get_args

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation
from scipy.stats import multivariate_normal

from quatops_estimation import eskf, motion
from quatops_estimation.filtering import Algorithm, RootState, update
from quatops_estimation.imm import Bank, Mode
from quatops_estimation.measurements import (
    GpsPosition,
    MeasurementModel,
    StarTracker,
    WorldVelocity,
)


def _prior() -> eskf.State:
    p = np.eye(19) * 0.01
    p[0, 0] = 1
    for i in (3, 15, 18):
        p[0, i] = p[i, 0] = 0.03
    p[6, 12] = p[12, 6] = -0.003
    return eskf.State(
        position=(1, 2, 3),
        velocity=(0, 0, 0),
        attitude=(sqrt(0.5), 0, 0, sqrt(0.5)),
        accel_bias=(0, 0, 0),
        gyro_bias=(0, 0, 0),
        residual_acceleration=(0, 0, 0),
        parameters={"drag": 0.5},
        covariance=p,
    )


@pytest.mark.parametrize("algorithm", get_args(Algorithm.__value__))
def test_correlated_fix_corrects_entire_estimate(algorithm: Algorithm) -> None:
    prior = _prior()
    r = np.array([[0.25, 0.1, 0], [0.1, 0.25, 0], [0, 0, 1]])
    fix = GpsPosition(position=(2, 2, 3), covariance=r)
    p = prior.covariance
    s = p[:3, :3] + r
    gain = np.linalg.solve(s, p[:3]).T
    result = update(prior, fix, algorithm=algorithm)
    assert result.accepted
    assert_allclose(result.innovation, [1, 0, 0])
    assert_allclose(result.innovation_covariance, s)
    assert_allclose(result.nis, np.linalg.inv(s)[0, 0])
    assert_allclose(result.log_likelihood, multivariate_normal.logpdf([1, 0, 0], cov=s))
    assert_allclose(
        result.state.coordinates(prior.attitude) - prior.coordinates(prior.attitude),
        gain[:, 0],
        atol=1e-14,
    )
    assert_allclose(result.state.covariance, p - gain @ p[:3], atol=1e-14)
    assert not result.innovation.flags.writeable
    assert not result.innovation_covariance.flags.writeable


@pytest.mark.parametrize("algorithm", get_args(Algorithm.__value__))
def test_tracker_body_chart_and_sign(algorithm: Algorithm) -> None:
    prior = _prior()
    # Right-compose a body x rotation after world z yaw.
    q = (
        Rotation.from_euler("z", 90, degrees=True) * Rotation.from_rotvec([0.1, 0, 0])
    ).as_quat()
    star = StarTracker(
        attitude=(q[3], q[0], q[1], q[2]), covariance=np.diag([0.01, 0.02, 0.03])
    )
    other = replace(star, attitude=(-q[3], -q[0], -q[1], -q[2]))
    result = update(prior, star, algorithm=algorithm)
    root = update(RootState.from_state(prior), other, algorithm=algorithm).state.full()
    assert_allclose(result.innovation, [0.1, 0, 0], atol=1e-14)
    assert_allclose(
        result.state.coordinates(prior.attitude)[6:9], [0.05, 0, 0], atol=1e-14
    )
    assert_allclose(result.state.gyro_bias, [-0.015, 0, 0], atol=1e-14)
    assert_allclose(root.attitude, result.state.attitude)
    assert_allclose(root.covariance, result.state.covariance, atol=1e-14)


@pytest.mark.parametrize("algorithm", get_args(Algorithm.__value__))
def test_antenna_offset(algorithm: Algorithm) -> None:
    prior = _prior()
    fix = GpsPosition(
        position=(1.2, 4, 3), lever_arm=(2, 0, 0), covariance=np.eye(3) * 0.02
    )
    assert_allclose(fix.residual(prior), [0.2, 0, 0], atol=1e-14)
    for i, d in enumerate(np.eye(19) * 1e-5):
        derivative = (fix.residual(prior.plus(-d)) - fix.residual(prior.plus(d))) / 2e-5
        assert_allclose(fix.jacobian(prior)[:, i], derivative, atol=1e-9)
    full = update(prior, fix, algorithm=algorithm)
    root = update(RootState.from_state(prior), fix, algorithm=algorithm)
    assert full.state.coordinates(prior.attitude)[8] < 0
    assert_allclose(root.state.full().covariance, full.state.covariance, atol=1e-14)
    assert_allclose(full.innovation[1], 0 if algorithm == "ekf" else 0.02, atol=0.001)


class _Height(MeasurementModel):
    def residual(self, point: eskf.Nominal) -> np.ndarray:
        return np.array([4 - point.position[2]])


@pytest.mark.parametrize("algorithm", get_args(Algorithm.__value__))
def test_custom_scalar_sensor_and_gate(algorithm: Algorithm) -> None:
    prior = _prior()
    sensor = _Height(covariance=np.array([[0.01]]))
    result = update(prior, sensor, algorithm=algorithm, max_nis=4)
    assert not result.accepted and result.state is prior
    assert_allclose(result.nis, 50)
    assert_allclose(
        update(prior, sensor, algorithm=algorithm, max_nis=result.nis).state.position,
        [1, 2, 3.5],
    )


def test_noise_contract() -> None:
    r = np.eye(3)
    v = WorldVelocity(velocity=(1, 2, 3), covariance=r)
    r[0, 0] = 2
    assert v.covariance[0, 0] == 1 and not v.covariance.flags.writeable
    for bad in (
        np.eye(2),
        np.zeros((3, 3)),
        np.triu(np.ones((3, 3))),
        np.eye(3) * np.nan,
    ):
        with pytest.raises(ValueError):
            replace(v, covariance=bad)
    with pytest.raises(ValueError, match="gate"):
        update(_prior(), v, max_nis=-1)
    with pytest.raises(ValueError, match="residual"):
        update(_prior(), _Height(covariance=np.eye(2)))


def test_bank_attitude_likelihood_and_rejection() -> None:
    prior = _prior().without_parameters(drop_acceleration=True)
    a = Mode(name="a", state=prior, model=motion.free_chain, probability=0.5)
    b = replace(a, name="b", state=replace(prior, attitude=(1, 0, 0, 0)))
    bank = Bank(modes=(a, b))
    assert bank.observe_attitude(prior.attitude, std=0.1).modes[0].probability > 0.99
    fix = GpsPosition(position=(10, 0, 0), covariance=np.eye(3))
    assert bank.update(fix, max_nis=1) is bank
    star = StarTracker(attitude=prior.attitude, covariance=np.eye(3) * 0.01)
    assert bank.update(star, max_nis=1).modes[1].probability == 0
