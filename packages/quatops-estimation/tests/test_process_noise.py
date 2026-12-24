"""Independent translation noise integrals and end-to-end covariance checks."""

from dataclasses import replace
from typing import get_args

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import solve_ivp

from quatops_estimation import eskf
from quatops_estimation.process_noise import Driver, ProcessNoise, WhiteNoise


def _state() -> eskf.State:
    return eskf.State(
        position=(0, 0, 0),
        velocity=(0, 0, 0),
        attitude=(1, 0, 0, 0),
        accel_bias=(0, 0, 0),
        gyro_bias=(0, 0, 0),
        covariance=np.zeros((15, 15)),
    )


def _step(
    state: eskf.State,
    dt: float,
    model: ProcessNoise | None,
    method: eskf.Propagation = "sola",
) -> eskf.State:
    return eskf.predict(
        state,
        accel=(0, 0, 0),
        gyro=(0, 0, 0),
        gravity=(0, 0, 0),
        dt=dt,
        accel_std=0,
        gyro_std=0,
        accel_walk_std=0,
        gyro_walk_std=0,
        method=method,
        process_noise=model,
    )


@pytest.mark.parametrize("driver, size", [("CWCV", 3), ("CWCA", 6), ("CWCJ", 9)])
@pytest.mark.parametrize("dt", [0.013, 1.7])
def test_colored_axes_against_covariance_ode(
    driver: Driver, size: int, dt: float
) -> None:
    density = np.array([[2.0, -0.3, 0.2], [-0.3, 1.0, 0.1], [0.2, 0.1, 0.5]])
    model = WhiteNoise(driver=driver, spectral_density=density)
    f = np.eye(size, k=3)
    source = np.zeros_like(f)
    source[-3:, -3:] = density
    density[:] = 0

    def rhs(t: float, flat: np.ndarray) -> np.ndarray:
        p = flat.reshape(size, size)
        return (f @ p + p @ f.T + source).ravel()

    ref = solve_ivp(
        rhs, (0, dt), np.zeros(size**2), rtol=1e-12, atol=1e-16, method="DOP853"
    )
    assert ref.success
    q = model(dt)
    assert_allclose(q, ref.y[:, -1].reshape(size, size), atol=1e-14, rtol=1e-10)
    assert np.linalg.eigvalsh(q)[0] > 0


@pytest.mark.parametrize("driver", get_args(Driver.__value__))
@pytest.mark.parametrize("method", get_args(eskf.Propagation.__value__))
def test_irregular_steps_preserve_the_chain(
    driver: Driver, method: eskf.Propagation
) -> None:
    state = _state()
    if driver == "CWCJ":
        state = state.with_residual_acceleration(std=0)
    model = WhiteNoise(driver=driver, spectral_density=0.7)
    one = _step(state, 1.0, model, method)
    split = _step(_step(state, 0.3, model, method), 0.7, model, method)
    assert_allclose(split.covariance, one.covariance, atol=1e-14)
    assert one.position == one.velocity == (0.0, 0.0, 0.0)
    expected = np.zeros_like(one.covariance)
    axes = list(range(6)) + [15, 16, 17]
    selected = axes[: len(model(1.0))]
    expected[np.ix_(selected, selected)] = model(1.0)
    assert_allclose(one.covariance, expected, atol=1e-14)


def test_jerk_acceleration_is_estimated_and_carried_forward() -> None:
    state = _state().with_residual_acceleration(std=0)
    step = _step(state, 1.0, WhiteNoise(driver="CWCJ", spectral_density=3.0))
    # Cov(a,v)=3/2 and Var(v)=1. Measurement variance is 1.
    corrected = eskf.observe_velocity(step, (2.0, 0.0, 0.0), std=1.0)
    assert corrected.residual_acceleration is not None
    assert_allclose(corrected.residual_acceleration, [1.5, 0, 0])
    assert_allclose(corrected.covariance[15, 15], 3.0 - 1.5**2 / 2)
    coast = _step(corrected, 2.0, None)
    assert_allclose(coast.velocity, [4.0, 0, 0])
    assert_allclose(coast.position[0], corrected.position[0] + 5.0)
    assert_allclose(coast.accel_bias, [0, 0, 0])


def test_custom_covariance_is_additive_and_uses_actual_step() -> None:
    calls = []

    def custom(dt: float) -> np.ndarray:
        calls.append(dt)
        return np.diag([dt, 0.0, 2 * dt])

    state = replace(_state(), covariance=np.eye(15))
    baseline = _step(state, 0.4, None)
    result = _step(state, 0.4, custom)
    assert calls == [0.4]
    assert_allclose(
        result.covariance - baseline.covariance,
        np.diag([0.4, 0.0, 0.8] + [0.0] * 12),
        atol=1e-14,
    )


def test_reject_invalid_models_and_incompatible_dimensions() -> None:
    state = _state()
    model = WhiteNoise(driver="CWCJ", spectral_density=1.0)
    with pytest.raises(ValueError, match="residual"):
        _step(state, 1.0, model)
    with pytest.raises(ValueError, match="already"):
        state.with_residual_acceleration(std=0).with_residual_acceleration(std=0)
    with pytest.raises(ValueError, match="18x18"):
        replace(state, residual_acceleration=(0, 0, 0))
    with pytest.raises(ValueError, match="3x3"):
        _step(state, 1.0, lambda dt: np.eye(5))
    with pytest.raises(ValueError, match="symmetric"):
        _step(state, 1.0, lambda dt: np.triu(np.ones((6, 6))))
    with pytest.raises(ValueError, match="semidefinite"):
        _step(state, 1.0, lambda dt: -np.eye(3))
    for bad in (-1.0, np.inf, np.nan):
        with pytest.raises(ValueError):
            WhiteNoise(driver="CWCA", spectral_density=bad)
        with pytest.raises(ValueError):
            model(bad)
        with pytest.raises(ValueError):
            state.with_residual_acceleration(std=bad)
