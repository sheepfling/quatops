"""Rate-driven EKF, joint load sensitivity and gyro outages."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from quatops_estimation import eskf
from quatops_estimation.angular import (
    AngularModel,
    BodyRate,
    ConstantAngularAcceleration,
    ConstantRate,
    RigidBody,
)
from quatops_estimation.forces import BodyThrust, TranslationalDynamics
from quatops_estimation.imm import Bank, Mode
from quatops_estimation.inference import Update

_ZERO = (0.0, 0.0, 0.0)
_BASE = eskf.State(
    position=_ZERO,
    velocity=_ZERO,
    attitude=(1.0, 0.0, 0.0, 0.0),
    gyro_bias=(0.01, -0.02, 0.03),
    accel_bias=_ZERO,
    covariance=0.01 * np.eye(15),
)
_THRUST = BodyThrust(thrust=(3.0, 0.0, 0.0), mass=2.0)
_MODEL = TranslationalDynamics(forces=[_THRUST], substeps=3)
_RATE = ConstantRate(spectral_density=0.0)
_ALPHA = ConstantAngularAcceleration(spectral_density=0.0)
_TORQUE = RigidBody(
    inertia=(2.0, 3.0, 4.0), torque=(0.0, 0.0, 2.0), spectral_density=0.0
)


def _advance(law: AngularModel, state: eskf.State) -> eskf.State:
    return law.predict(
        state, model=_MODEL, dt=0.1, gyro_walk_std=0.0, accel_walk_std=0.0
    )


@pytest.mark.parametrize("law", [_RATE, _ALPHA, _TORQUE])
def test_joint_linearization(law: AngularModel) -> None:
    base = _THRUST.initialize(_BASE, prior=np.eye(4) * 0.02)
    state = law.initialize(
        base,
        rate=(0.3, -0.4, 0.5),
        acceleration=(0.1, 0.2, 0.3) if law is _ALPHA else None,
        prior=0.1 * np.eye(6 if law is _ALPHA else 3),
    )
    result = _advance(law, state)

    def shifted(dx: np.ndarray) -> np.ndarray:
        value = _advance(law, eskf.with_covariance(state.plus(dx), state.covariance))
        return value.coordinates(result.attitude)

    eps = 1e-5
    f = np.column_stack(
        [(shifted(x) - shifted(-x)) / (2 * eps) for x in eps * np.eye(state.dimension)]
    )
    assert_allclose(result.covariance, f @ state.covariance @ f.T, atol=1e-10)
    assert np.linalg.norm(result.covariance[3:6, 19:22]) > 1e-5
    assert_allclose(result.covariance[6:9, 12:15], 0, atol=1e-15)


def test_rate_and_torque_competition_through_dropout() -> None:
    state = _RATE.initialize(_BASE, rate=_ZERO, prior=0.001 * np.eye(3))
    laws = {"steady": _RATE, "powered": _TORQUE}
    bank = Bank(
        modes=tuple(
            Mode(
                name=name,
                model=_MODEL,
                probability=0.5,
                state=state,
                enter=lambda s: _RATE.initialize(
                    s, rate=_ZERO, prior=0.001 * np.eye(3)
                ),
                state_group="rates",
            )
            for name in laws
        )
    )
    for _ in range(10):
        bank = bank.predict_angular(
            transition=np.eye(2),
            rotation=lambda m: laws[m.name],
            dt=0.1,
            gyro_walk_std=0.0,
            accel_walk_std=0.0,
        )
    powered = bank.modes[1].state
    assert_allclose(
        Rotation.from_quat(np.roll(powered.attitude, -1)).as_rotvec(),
        [0, 0, 0.25],
        atol=1e-12,
    )
    assert powered.parameters["omega_z"] == pytest.approx(0.5)
    assert powered.velocity[1] > 0
    gyro = BodyRate(gyro=(0.01, -0.02, 0.53), covariance=1e-4 * np.eye(3))
    assert_allclose(gyro.residual(powered), 0, atol=1e-12)
    assert bank.update(gyro).modes[1].probability > 0.999
    with pytest.raises(ValueError, match="initialize"):
        gyro.residual(_BASE)


def test_integrated_angular_noise() -> None:
    law = ConstantAngularAcceleration(spectral_density=2.0)
    state = law.initialize(
        replace(_BASE, covariance=np.zeros((15, 15))),
        rate=_ZERO,
        acceleration=_ZERO,
        prior=np.zeros((6, 6)),
    )
    p = _advance(law, state).covariance
    assert_allclose(p[[6, 15, 18], 18], 2 * np.array([0.1**3 / 6, 0.1**2 / 2, 0.1]))
    assert p[6, 6] == pytest.approx(2 * 0.1**5 / 20)
    with pytest.raises(ValueError, match="acceleration"):
        law.initialize(_BASE, rate=_ZERO, prior=np.eye(3))
    with pytest.raises(ValueError, match="inertia"):
        RigidBody(inertia=(1.0, 1.0, 3.0), spectral_density=0.0)


def test_interval_observation_conditions_shared_noise() -> None:
    # Independent 1D Gaussian reference for angle, bias and rate along one axis.
    law = ConstantRate(spectral_density=0.06)
    state = law.initialize(_BASE, rate=_ZERO, prior=0.04 * np.eye(3))
    dt = 0.2
    sensor = np.kron([[0.002, 0.0005], [0.0005, 0.001]], np.eye(3))
    innovation = 0.01
    result = law.predict_increment(
        state,
        model=_MODEL,
        dt=dt,
        delta_angle=tuple(dt * np.array(_BASE.gyro_bias) + [innovation, 0.0, 0.0]),
        gyro_noise=sensor,
    )
    increment_var = 0.04 * dt**2 + 0.06 * dt**3 / 3
    s = increment_var + 0.01 * dt**2 + 0.002
    cross = np.array([increment_var, 0.01 * dt + 0.0005, 0.04 * dt + 0.06 * dt**2 / 2])
    p = np.array(
        [
            [0.01 + increment_var, 0.0, cross[2]],
            [0.0, 0.011, 0.0],
            [cross[2], 0.0, 0.04 + 0.06 * dt],
        ]
    )
    axes = [6, 12, 15]
    assert_allclose(
        result.state.covariance[np.ix_(axes, axes)],
        p - np.outer(cross, cross) / s,
        atol=1e-13,
    )
    assert result.nis == pytest.approx(innovation**2 / s)
    assert result.mean_rate[0] == pytest.approx(increment_var * innovation / (dt * s))
    assert result.state.parameters["omega_x"] == pytest.approx(
        cross[2] * innovation / s
    )
    assert result.state.gyro_bias[0] == pytest.approx(0.01 + cross[1] * innovation / s)
    with pytest.raises(ValueError, match="6x6"):
        law.predict_increment(
            state, model=_MODEL, dt=dt, delta_angle=_ZERO, gyro_noise=np.eye(3)
        )


def test_mean_and_endpoint_differ_under_acceleration() -> None:
    state = _ALPHA.initialize(
        _BASE, rate=_ZERO, acceleration=(0.0, 0.0, 1.0), prior=np.eye(6)
    )
    result = _ALPHA.predict_increment(
        state,
        model=_MODEL,
        dt=0.2,
        delta_angle=(0.002, -0.004, 0.026),
        gyro_noise=np.eye(6) * 1e-7,
    )
    assert result.nis == pytest.approx(0.0)
    assert result.mean_rate[2] == pytest.approx(0.1)
    assert result.state.parameters["omega_z"] == pytest.approx(0.2)


def test_bank_increment_uses_normalized_predictive_density_once() -> None:
    def enter(nav: eskf.State) -> eskf.State:
        return _RATE.initialize(nav, rate=_ZERO, prior=np.eye(3) * 0.01)

    wide = ConstantRate(spectral_density=2.0)
    laws = {"steady": _RATE, "wide": wide}
    bank = Bank(
        modes=tuple(
            Mode(
                name=name,
                probability=0.5,
                state=enter(_BASE),
                model=_MODEL,
                enter=enter,
                state_group="rate",
            )
            for name in laws
        )
    )
    dt = 0.2
    delta = tuple(dt * np.array(_BASE.gyro_bias))
    noise = np.eye(6) * 0.0001
    updates: list[Update[Mode]] = []
    result = bank.predict_increment(
        rotation=lambda m: laws[m.name],
        dt=dt,
        delta_angle=delta,
        gyro_noise=noise,
        transition=np.eye(2),
        on_mode=updates.append,
    )
    variance = 0.02 * dt**2 + 0.0001
    weights = np.array([variance, variance + 2 * dt**3 / 3]) ** -1.5
    assert_allclose([m.probability for m in result.modes], weights / weights.sum())
    for m, update in zip(result.modes, updates, strict=True):
        expected = laws[m.name].predict_increment(
            enter(_BASE), model=_MODEL, dt=dt, delta_angle=delta, gyro_noise=noise
        )
        assert_allclose(m.state.covariance, expected.state.covariance)
        assert update.nis == pytest.approx(0)
        assert not update.innovation.flags.writeable
        assert not update.innovation_covariance.flags.writeable
    assert_allclose(bank.estimate().covariance, _BASE.covariance)
    with pytest.raises(ValueError, match="full covariance"):
        replace(
            bank, modes=tuple(replace(m, square_root=True) for m in bank.modes)
        ).predict_increment(
            rotation=lambda m: _RATE,
            dt=dt,
            delta_angle=delta,
            gyro_noise=noise,
            transition=np.eye(2),
        )
