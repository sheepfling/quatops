"""Independent chain oracles and discrete event timing."""

from typing import get_args

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.linalg import expm

from quatops_estimation.chains import Layout, transition


@pytest.mark.parametrize("layout", get_args(Layout.__value__))
def test_chain_matches_van_loan(layout: Layout) -> None:
    n = 3 * len(layout)
    f = np.eye(n, k=3)
    axes = np.array([[2.0, -0.3, 0.0], [-0.3, 1.0, 0.0], [0.0, 0.0, 0.0]])
    source = np.zeros_like(f)
    source[-3:, -3:] = axes
    dt = 1.37
    ref = expm(dt * np.block([[f, source], [np.zeros_like(f), -f.T]]))
    step = transition(layout, dt, spectral_density=axes)
    assert_allclose(step.phi, ref[:n, :n], atol=1e-14)
    assert_allclose(step.noise, ref[:n, n:] @ ref[:n, :n].T, atol=1e-14)
    first = transition(layout, 0.31, spectral_density=axes)
    last = transition(layout, dt - 0.31, spectral_density=axes)
    assert_allclose(
        step.noise, last.phi @ first.noise @ last.phi.T + last.noise, atol=1e-14
    )


@pytest.mark.parametrize("layout", get_args(Layout.__value__))
def test_one_increment_survives_zero_time(layout: Layout) -> None:
    event = transition(layout, 0.0, start_increment=2.0)
    flow = transition(layout, 1.3)
    combined = transition(layout, 1.3, start_increment=2.0)
    assert_allclose(flow.noise, 0.0)
    assert_allclose(event.phi, np.eye(3 * len(layout)))
    assert_allclose(event.noise, np.diag([0.0] * (3 * len(layout) - 3) + [2.0] * 3))
    assert_allclose(combined.noise, flow.phi @ event.noise @ flow.phi.T)


def test_held_input_is_one_draw_per_interval() -> None:
    held = transition("PV", 2.0, held_acceleration=1.0)
    continuous = transition("PV", 2.0, spectral_density=2.0)
    assert_allclose(held.phi, continuous.phi)
    assert_allclose(held.noise, np.kron([[4.0, 4.0], [4.0, 4.0]], np.eye(3)))
    assert np.linalg.matrix_rank(held.noise) == 3
    assert np.linalg.matrix_rank(continuous.noise) == 6
    assert_allclose(transition("PV", 0.0, held_acceleration=1.0).noise, 0.0)
    assert_allclose(
        transition("PV", 2.0, held_acceleration=1.0, spectral_density=2.0).noise,
        held.noise + continuous.noise,
    )


def test_invalid_chain_inputs() -> None:
    with pytest.raises(ValueError):
        transition("PVA", 1.0, held_acceleration=1.0)
    with pytest.raises(ValueError):
        transition("PV", -1.0)
    with pytest.raises(ValueError):
        transition("PVAJ", 1.0, spectral_density=-1.0)
    with pytest.raises(ValueError):
        transition("P", 1.0, start_increment=-np.eye(3))
