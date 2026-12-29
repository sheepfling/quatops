"""Scalar soft bounds, regime changes and joint navigation covariance."""

from dataclasses import replace
from math import exp, log

import numpy as np
import pytest
from numpy.testing import assert_allclose

from quatops_estimation import eskf
from quatops_estimation.aerodynamics import Aerodynamics
from quatops_estimation.forces import BodyThrust, TranslationalDynamics
from quatops_estimation.parameters import PiecewiseOU

_MODEL = PiecewiseOU(
    lower=1, upper=3, equilibrium=2, lower_rate=2, upper_rate=1, spectral_density=0.04
)


@pytest.mark.parametrize("value", [1.0, 1.5, 3.0])
def test_free_region(value: float) -> None:
    result = _MODEL(value, 2.0)
    assert result.value == value and result.derivative == 1
    assert result.variance == pytest.approx(0.08)


@pytest.mark.parametrize(("value", "rate", "bound"), [(0.0, 2.0, 1.0), (4.0, 1.0, 3.0)])
def test_split(value: float, rate: float, bound: float) -> None:
    crossing = log(2) / rate
    outside = _MODEL(value, 0.1)
    assert outside.value == pytest.approx(2 + (value - 2) * exp(-rate * 0.1))
    assert outside.derivative == pytest.approx(exp(-rate * 0.1))
    assert outside.variance == pytest.approx(0.04 * (1 - exp(-0.2 * rate)) / (2 * rate))
    free = _MODEL(value, crossing + 1)
    assert free.value == pytest.approx(bound)
    assert free.derivative == 0.0
    model = replace(_MODEL, interior_rate=0.1)
    result = model(value, crossing + 1)
    assert result.value == pytest.approx(2 + (bound - 2) * exp(-0.1))
    assert result.variance == pytest.approx(
        0.04 * (0.75 / (2 * rate) * exp(-0.2) + (1 - exp(-0.2)) / 0.2)
    )
    eps = 1e-6
    assert result.derivative == pytest.approx(
        (
            model(value + eps, crossing + 1).value
            - model(value - eps, crossing + 1).value
        )
        / (2 * eps)
    )


def test_invalid() -> None:
    with pytest.raises(ValueError):
        replace(_MODEL, interior_rate=1)
    with pytest.raises(ValueError):
        replace(_MODEL, upper=2)
    with pytest.raises(ValueError):
        replace(_MODEL, spectral_density=-1)
    with pytest.raises(ValueError):
        replace(_MODEL, lower_rate=float("nan"))
    with pytest.raises(ValueError):
        _MODEL(1, -1)


def test_coupled_flow() -> None:
    nav = eskf.State(
        position=(0, 0, 0),
        velocity=(1.0, 0.0, 0.0),
        attitude=(1.0, 0.0, 0.0, 0.0),
        accel_bias=(0.0, 0.0, 0.0),
        gyro_bias=(0.0, 0.0, 0.0),
        covariance=np.eye(15),
    )
    air = Aerodynamics.csac(coefficient=4.0, density=0.1)
    state = air.initialize(nav, prior=np.array([[0.01]]))
    models = {"drag": replace(_MODEL, interior_rate=0.1)}
    motion = TranslationalDynamics(forces=[air], parameter_models=models, substeps=4)
    models.clear()
    expected = motion(state, 1.0)
    assert expected.noise is not None
    assert expected.noise[-1, -1] == pytest.approx(
        motion.parameter_models["drag"](4, 1).variance
    )

    def output(value: float) -> np.ndarray:
        step = motion(replace(state, parameters={"drag": value}), 1.0)
        return np.array([*step.position, *step.velocity, step.parameters["drag"]])

    assert_allclose(
        expected.jacobian[:, -1],
        (output(4 + 1e-6) - output(4 - 1e-6)) / 2e-6,
        atol=1e-8,
    )
    predicted = eskf.predict_motion(
        state,
        model=motion,
        dt=1.0,
        gyro=(0.0, 0.0, 0.0),
        gyro_std=0.0,
        gyro_walk_std=0.0,
        accel_walk_std=0.0,
    )
    assert predicted.covariance[-1, -1] == pytest.approx(
        0.01 * expected.jacobian[-1, -1] ** 2 + expected.noise[-1, -1]
    )
    assert 15 in motion.prediction_partition(state).nonlinear
    with pytest.raises(ValueError, match="existing parameters"):
        motion(nav, 1.0)
    thrust = BodyThrust(thrust=(0, 1, 0), mass=10, mass_flow=1)
    conflict = TranslationalDynamics(
        forces=[thrust], parameter_models={"mass_kg": _MODEL}
    )
    with pytest.raises(ValueError, match="force-defined"):
        conflict(thrust.initialize(nav, prior=np.eye(4)), 1.0)


def test_unexplained_braking_can_move_a_constant_estimate() -> None:
    nav = eskf.State(
        position=(0, 0, 0),
        velocity=(10.0, 0.0, 0.0),
        attitude=(1.0, 0.0, 0.0, 0.0),
        accel_bias=(0.0, 0.0, 0.0),
        gyro_bias=(0.0, 0.0, 0.0),
        covariance=np.eye(15) * 1e-8,
    )
    air = Aerodynamics.csac(coefficient=0.01, density=1.0)
    state = air.initialize(nav, prior=np.array([[0.005**2]]))
    constant = TranslationalDynamics(forces=[air])
    prior = eskf.predict_motion(
        state,
        model=constant,
        dt=0.1,
        gyro=(0.0, 0.0, 0.0),
        gyro_std=0.0,
        gyro_walk_std=0.0,
        accel_walk_std=0.0,
    )
    corrected = eskf.observe_velocity(prior, (9.7, 0.0, 0.0), std=0.01)
    high = corrected.parameters["drag"]
    assert high > 0.012
    restoring = replace(
        constant,
        parameter_models={
            "drag": PiecewiseOU(
                lower=0.008,
                upper=0.012,
                equilibrium=0.01,
                lower_rate=1.0,
                upper_rate=1.0,
            )
        },
    )
    assert constant(corrected, 0.2).parameters["drag"] == high
    assert 0.012 < restoring(corrected, 0.2).parameters["drag"] < high
    assert restoring(corrected, 3.0).parameters["drag"] == pytest.approx(0.012)
