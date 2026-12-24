"""Aerodynamic load signs, sensitivities and prescribed environment changes."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from quatops_estimation.aerodynamics import Aerodynamics


@pytest.mark.parametrize(
    "model",
    [
        Aerodynamics(representation="scalar", coefficient=0.02, density=1.2),
        Aerodynamics(
            representation="cartesian", coefficient=(-0.02, 0.004, 0.001), density=1.2
        ),
        Aerodynamics(
            representation="vtc",
            coefficient=(-0.02, 0.004, 0.001),
            density=1.2,
            reference_axis=(0.3, -0.5, 0.7),
        ),
    ],
)
def test_load_differentials(model: Aerodynamics) -> None:
    v = np.array([36.0, 22.0, -3.0])
    load = model.load(v)
    eps = 1e-5
    numeric = np.column_stack(
        [
            (model.load(v + d).acceleration - model.load(v - d).acceleration)
            / (2 * eps)
            for d in eps * np.eye(3)
        ]
    )
    assert_allclose(load.velocity_jacobian, numeric, atol=1e-9)
    assert_allclose(
        load.density_derivative, replace(model, density=1.0).load(v).acceleration
    )
    assert_allclose(
        load.coefficient_jacobian @ np.atleast_1d(model.coefficient), load.acceleration
    )
    assert_allclose(model.load(np.zeros(3)).velocity_jacobian, 0.0)


def test_flow_frame_and_covariance() -> None:
    model = Aerodynamics(
        representation="vtc",
        density=2.0,
        coefficient=(-1.0, 2.0, 3.0),
        wind=(1.0, 0.0, 0.0),
    )
    load = model.load([3.0, 0.0, 0.0])
    assert_allclose(load.acceleration, [-8.0, 16.0, 24.0])
    rotated = replace(model, reference_axis=(0.0, 1.0, 0.0)).load([3.0, 0.0, 0.0])
    assert_allclose(rotated.acceleration, [-8.0, 24.0, -16.0])
    assert_allclose(
        rotated.acceleration_covariance(np.diag([1.0, 2.0, 3.0])),
        64 * np.diag([1.0, 3.0, 2.0]),
    )
    assert_allclose(model.load(model.wind).acceleration, 0.0)
    with pytest.raises(ValueError, match="singular"):
        model.load([1.0, 0.0, 1.0])


def test_scalar_drag_equivalence_and_limits() -> None:
    model = Aerodynamics(representation="scalar", density=1.0, coefficient=0.1)
    equivalent = replace(model, representation="vtc", coefficient=(-0.1, 0.0, 0.0))
    v = np.array([1.0, -2.0, 3.0])
    assert_allclose(model.load(v).acceleration, equivalent.load(v).acceleration)
    assert_allclose(
        model.load(v).acceleration_covariance(np.array([[0.5]])), 7 * np.outer(v, v)
    )
    assert_allclose(replace(model, density=0.0).load(v).acceleration, 0.0)
    with pytest.raises(ValueError):
        replace(model, density=-1.0)
    with pytest.raises(ValueError):
        replace(model, coefficient=(1.0, 2.0, 3.0))
    with pytest.raises(ValueError):
        replace(model, representation="cartesian")


def test_coefficient_evolution_distinguishes_events_and_elapsed_time() -> None:
    model = Aerodynamics(representation="scalar", coefficient=0.2, density=1.0)
    variance = np.array([[0.04]])
    assert_allclose(model.coefficient_transition(3.0).noise, 0.0)
    assert_allclose(
        model.coefficient_transition(3.0, spectral_density=variance).noise, 3 * variance
    )
    assert_allclose(
        model.coefficient_transition(0.0, increment=variance).noise, variance
    )
    rate = model.coefficient_transition(3.0, constant_rate=True)
    assert_allclose(rate.phi @ [0.2, 0.01], [0.23, 0.01])
    assert_allclose(rate.noise, 0.0)
    vector = replace(model, representation="cartesian", coefficient=(1.0, 2.0, 3.0))
    assert_allclose(
        vector.coefficient_transition(2.0, constant_rate=True).phi[:3, 3:],
        2 * np.eye(3),
    )
    with pytest.raises(ValueError):
        vector.coefficient_transition(1.0, increment=variance)


def test_csac_and_cvac_direction_contracts() -> None:
    scalar = Aerodynamics.csac(coefficient=0.02, density=1.2)
    fixed = Aerodynamics.cvac(
        frame="cartesian", coefficient=(-0.02, 0.0, 0.0), density=1.2
    )
    local = Aerodynamics.cvac(frame="vtc", coefficient=(-0.02, 0.0, 0.0), density=1.2)
    for v in ([10.0, 0.0, 0.0], [0.0, 10.0, 0.0]):
        assert_allclose(scalar.load(v).acceleration, local.load(v).acceleration)
        assert_allclose(fixed.load(v).acceleration, [-2.4, 0.0, 0.0])
