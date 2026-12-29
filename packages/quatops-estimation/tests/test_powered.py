"""Independent turn integration, parameter recovery and density checks."""

from dataclasses import replace
from math import pi, sqrt

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import quad_vec
from scipy.spatial.transform import Rotation

from quatops_estimation import eskf, filtering
from quatops_estimation.aerodynamics import (
    Aerodynamics,
    DensityLevel,
    LayeredAtmosphere,
)
from quatops_estimation.forces import BodyThrust, TranslationalDynamics
from quatops_estimation.inference import Rule
from quatops_estimation.measurements import WorldVelocity

_STATE = eskf.State(
    position=(0.0, 0.0, 0.0),
    velocity=(0.0, 0.0, 0.0),
    attitude=(1.0, 0.0, 0.0, 0.0),
    accel_bias=(0.0, 0.0, 0.0),
    gyro_bias=(0.0, 0.0, 0.0),
    covariance=np.zeros((15, 15)),
)
_BURN = BodyThrust(thrust=(100.0, 0.0, 0.0), mass=20.0, mass_flow=1.0)
_MODEL = TranslationalDynamics(forces=[_BURN], substeps=8)
_RATE = np.array([0.1, -0.2, 0.8])


def _oracle(gyro: np.ndarray) -> np.ndarray:
    def integrand(t: float) -> np.ndarray:
        a = Rotation.from_rotvec(gyro * t).apply(_BURN.thrust) / (_BURN.mass - t)
        return np.concatenate([(1 - t) * a, a])

    result, _ = quad_vec(integrand, 0.0, 1.0)
    angle = (Rotation.from_rotvec(_RATE).inv() * Rotation.from_rotvec(gyro)).as_rotvec()
    return np.concatenate([result, angle])


def test_rotating_thrust_and_shared_gyro_noise() -> None:
    propagated = eskf.predict_motion(
        _STATE,
        model=_MODEL,
        dt=1.0,
        gyro=_RATE,
        gyro_std=0.02,
        gyro_walk_std=0.0,
        accel_walk_std=0.0,
    )
    assert_allclose(
        [*propagated.position, *propagated.velocity], _oracle(_RATE)[:6], atol=2e-6
    )
    h = 1e-5
    gain = np.column_stack(
        [(_oracle(_RATE + d) - _oracle(_RATE - d)) / (2 * h) for d in h * np.eye(3)]
    )
    assert_allclose(propagated.covariance[:9, :9], 0.02**2 * gain @ gain.T, atol=1e-8)
    step = _MODEL.with_gyro(tuple(_RATE))(_STATE, 1.0)
    assert_allclose(step.jacobian[3:6, 12:15], -gain[3:6], atol=2e-6)
    assert step.gyro_jacobian is not None
    assert not step.gyro_jacobian.flags.writeable


def test_coupled_jacobian_and_remaining_mass() -> None:
    state = _BURN.initialize(
        replace(_STATE, gyro_bias=(0.01, 0.03, -0.04)), prior=np.eye(4)
    )
    model = _MODEL.with_gyro(tuple(_RATE))

    def output(x: eskf.Nominal) -> np.ndarray:
        end = model(x, 1.0)
        return np.array([*end.position, *end.velocity, *end.parameters.values()])

    eps = 1e-5
    numeric = np.column_stack(
        [
            (output(state.plus(d)) - output(state.plus(-d))) / (2 * eps)
            for d in eps * np.eye(state.dimension)
        ]
    )
    assert_allclose(model(state, 1.0).jacobian, numeric, atol=1e-8)
    assert model(state, 1.0).parameters["mass_kg"] == 19.0
    with pytest.raises(ValueError, match="mass"):
        model(state, 21.0)


@pytest.mark.parametrize("rule", ["ekf", "ckf", "ukf", "hybrid"])
def test_correction_observes_ratio_and_carries_uncertainty(rule: Rule) -> None:
    state = _BURN.initialize(_STATE, prior=np.diag([4.0, 1.0, 1.0, 0.25]))
    nav = filtering.predict(
        filtering.RootState.from_state(state),
        model=_MODEL,
        dt=1.0,
        gyro=(0.0, 0.0, pi / 2),
        gyro_std=0.0,
        gyro_walk_std=0.0,
        accel_walk_std=0.0,
        algorithm=rule,
    )
    predicted = nav.full()
    assert predicted.velocity[1] > 3.0
    assert predicted.parameters["mass_kg"] == pytest.approx(19.0)
    reading = WorldVelocity(
        velocity=tuple(np.array(predicted.velocity) * 1.02),
        covariance=0.001 * np.eye(3),
    )
    posterior = filtering.update(nav, reading).state.full()
    assert posterior.parameters["mass_kg"] < 19.0
    assert posterior.parameters["thrust_x"] > 100.0
    assert 0.0 < posterior.covariance[-1, -1] < 0.25
    assert 0.0 < posterior.covariance[-4, -4] < 4.0


def test_tabulated_density_and_air_gradient() -> None:
    radius = 6378137.0
    air = Aerodynamics.csac(coefficient=0.003, density=1.0)
    shell = LayeredAtmosphere.standard(
        air=air, radius=radius, angular_velocity=(0.0, 0.0, 7e-5)
    )
    assert shell.density(0.0) == pytest.approx(1.225)
    assert shell.density(200000.0) == pytest.approx(2.5407e-10, abs=1e-19)
    assert shell.density(7500.0) == pytest.approx(sqrt(0.73643 * 0.41351))
    with pytest.raises(ValueError, match="outside"):
        shell.density(500001.0)
    with pytest.raises(ValueError):
        replace(shell, levels=[DensityLevel(altitude=0.0, density=1.0)] * 2)
    state = _BURN.initialize(
        replace(
            _STATE, position=(radius + 7500.0, 0.0, 0.0), velocity=(35.0, 520.0, 0.0)
        ),
        prior=np.eye(4),
    )
    model = TranslationalDynamics(forces=[shell, _BURN])
    h = 0.01
    numerical = np.column_stack(
        [
            (
                np.asarray(model.acceleration(state.plus(d)))
                - model.acceleration(state.plus(-d))
            )
            / (2 * h)
            for d in h * np.eye(19)[:3]
        ]
    )
    assert_allclose(shell.evaluate(state, 0.0).jacobian[:, :3], numerical, atol=1e-10)
