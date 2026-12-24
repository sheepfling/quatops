"""A consumer-defined air load and decaying parameter with derivative checks."""

from dataclasses import dataclass, replace
from math import exp

import numpy as np
import pytest
from numpy.testing import assert_allclose

from quatops_estimation.eskf import Nominal
from quatops_estimation.forces import Force, ForceEvaluation, TranslationalDynamics
from quatops_estimation.parameters import ParameterStep


@dataclass(frozen=True, slots=True, kw_only=True)
class _Decay:
    rate: float

    def __call__(self, value: float, dt: float) -> ParameterStep:
        derivative = exp(-self.rate * dt)
        return ParameterStep(
            value=derivative * value, derivative=derivative, variance=0.0
        )


class _LinearDrag(Force):
    # A linear resistance law for a still fluid. Damping has units 1/s.
    def evaluate(self, state: Nominal, elapsed: float) -> ForceEvaluation:
        damping = state.parameters["damping"]
        velocity = np.asarray(state.velocity)
        derivative = np.zeros((3, state.dimension))
        derivative[:, 3:6] = -damping * np.eye(3)
        axis = (
            state.dimension
            - len(state.parameters)
            + tuple(state.parameters).index("damping")
        )
        derivative[:, axis] = -velocity
        return ForceEvaluation(acceleration=-damping * velocity, jacobian=derivative)


def test_decaying_resistance() -> None:
    model = TranslationalDynamics(
        forces=[_LinearDrag()],
        parameter_models={"damping": _Decay(rate=0.25)},
        substeps=8,
    )
    point = Nominal(
        position=(0.0, 0.0, 0.0),
        velocity=(4.0, -2.0, 1.0),
        attitude=(1.0, 0.0, 0.0, 0.0),
        gyro_bias=(0.0, 0.0, 0.0),
        accel_bias=(0.0, 0.0, 0.0),
        parameters={"damping": 0.3},
    )
    step = model(point, 0.5)
    # Integral of the exponentially decaying coefficient over this interval.
    duration = (1 - exp(-0.25 * 0.5)) / 0.25
    truth = np.asarray(point.velocity) * exp(-0.3 * duration)
    assert_allclose(step.velocity, truth, rtol=1e-8)
    assert_allclose(step.jacobian[3:6, -1], -duration * truth, rtol=1e-7)
    assert step.parameters["damping"] == pytest.approx(0.3 * exp(-0.125))
    with pytest.raises(ValueError):
        replace(_Decay(rate=0.25)(1.0, 0.5), variance=-1.0)
