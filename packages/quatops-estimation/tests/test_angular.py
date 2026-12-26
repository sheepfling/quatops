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
