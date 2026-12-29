"""Independent checks of the local-error attitude filter."""

from __future__ import annotations

from importlib.util import find_spec

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import solve_ivp
from scipy.spatial.transform import Rotation

from quatops.python.hamilton import Quaternion
from quatops_estimation.mekf import (
    Propagation,
    State,
    observe_attitude,
    observe_vector,
    predict,
)

_NUMBA = pytest.param(
    "numba",
    marks=pytest.mark.skipif(
        find_spec("numba") is None, reason="optional compiled predictor"
    ),
)


def _rotation(q: Quaternion) -> Rotation:
    w, x, y, z = q
    return Rotation.from_quat([x, y, z, w])


def _initial() -> State:
    return State(
        attitude=(1.0, 0.0, 0.0, 0.0),
        bias=(0.0, 0.0, 0.0),
        covariance=np.eye(6),
    )


def test_prediction_uses_body_rate_and_discrete_noise_units() -> None:
    p = np.diag([1.0, 2, 3, 4, 5, 6])
    state = State((1, 1, 0, 0), (0.1, 0.2, 0.3), p)
    p[:] = 0
    assert not state.covariance.flags.writeable
    dt = 0.25
    result = predict(state, (0.1, 0.2, 1.3), dt=dt, gyro_std=0.2, bias_walk_std=0.3)
    turn = Rotation.from_rotvec([0, 0, dt])
    expected = Rotation.from_euler("x", 90, degrees=True) * turn
    assert_allclose(
        _rotation(result.attitude).as_matrix(), expected.as_matrix(), atol=1e-14
    )
    assert result.bias == state.bias
    r = turn.as_matrix()
    bias = np.diag([4.0, 5, 6])
    expected_angle = r.T @ np.diag([1.0, 2, 3]) @ r + dt**2 * (
        bias + 0.2**2 * np.eye(3)
    )
    assert_allclose(result.covariance[:3, :3], expected_angle, atol=1e-14)
    assert_allclose(result.covariance[:3, 3:], -dt * bias)
    assert_allclose(result.covariance[3:, 3:], bias + dt * 0.3**2 * np.eye(3))


def test_one_direction_retains_heading_uncertainty() -> None:
    result = observe_vector(_initial(), world=(0, 0, 2), body=(0, 0, 2), std=1)
    assert_allclose(result.covariance, np.diag([0.2, 0.2, 1, 1, 1, 1]))


def test_attitude_innovation_is_local_and_sign_invariant() -> None:
    state = State((1, 1, 0, 0), (0, 0, 0), np.eye(6))
    measured = (0.5, 0.5, -0.5, 0.5)
    opposite = (-0.5, -0.5, 0.5, -0.5)
    expected = _rotation(state.attitude) * Rotation.from_euler("z", 45, degrees=True)
    for q in (measured, opposite):
        result = observe_attitude(state, q, std=1)
        assert_allclose(
            _rotation(result.attitude).as_matrix(), expected.as_matrix(), atol=1e-14
        )


def test_injection_and_reset_against_numerical_derivatives() -> None:
    # Non-diagonal blocks expose a wrong correction side or missing reset.
    rng = np.random.default_rng(47)
    a = rng.normal(size=(6, 6))
    state = State((1, -0.2, 0.1, 0.3), (0, 0, 0), a @ a.T + np.eye(6))
    base = _rotation(state.attitude)
    world = np.array([0.2, 0.1, -1])
    body = base.inv().apply(world) + [0.06, 0.04, 0.01]
    result = observe_vector(state, world=world, body=body, std=0.2)

    def sensor(d: np.ndarray) -> np.ndarray:
        return (base * Rotation.from_rotvec(d)).inv().apply(world)

    eps = 1e-6
    steps = eps * np.eye(3)
    h = np.zeros((3, 6))
    h[:, :3] = np.column_stack([(sensor(d) - sensor(-d)) / (2 * eps) for d in steps])
    # Information form gives an independent posterior before re-centering.
    posterior = np.linalg.inv(np.linalg.inv(state.covariance) + h.T @ h / 0.2**2)
    correction = posterior @ h.T @ (body - sensor(np.zeros(3))) / 0.2**2
    turn = Rotation.from_rotvec(correction[:3])
    assert_allclose(
        _rotation(result.attitude).as_matrix(), (base * turn).as_matrix(), atol=1e-9
    )
    assert_allclose(result.bias, correction[3:], atol=1e-9)

    def reset(d: np.ndarray) -> np.ndarray:
        return (turn.inv() * Rotation.from_rotvec(correction[:3] + d)).as_rotvec()

    g = np.eye(6)
    g[:3, :3] = np.column_stack([(reset(d) - reset(-d)) / (2 * eps) for d in steps])
    assert_allclose(result.covariance, g @ posterior @ g.T, atol=1e-8)


def test_noisy_turns_recover_bias_and_attitude() -> None:
    rng = np.random.default_rng(121)
    truth = Rotation.identity()
    bias = np.array([0.01, -0.02, 0.015])
    state = State((1, 0.05, -0.04, 0.03), (0, 0, 0), np.diag([0.04] * 3 + [0.0025] * 3))
    for i in range(1000):
        rate = np.array([0.25, 0.1 * np.sin(i / 100), -0.3])
        truth = truth * Rotation.from_rotvec(rate * 0.01)
        gyro = rate + bias + rng.normal(scale=0.002, size=3)
        state = predict(state, gyro, dt=0.01, gyro_std=0.002, bias_walk_std=0.0001)
        if (i + 1) % 10 == 0:
            for world in np.eye(3)[:2]:
                body = truth.inv().apply(world) + rng.normal(scale=0.01, size=3)
                state = observe_vector(state, world=world, body=body, std=0.01)
            assert np.linalg.eigvalsh(state.covariance)[0] > 0
    assert (truth.inv() * _rotation(state.attitude)).magnitude() < 0.008
    assert_allclose(state.bias, bias, atol=0.002)


def test_reject_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="semidefinite"):
        State((1, 0, 0, 0), (0, 0, 0), -np.eye(6))
    with pytest.raises(ValueError, match="dt"):
        predict(_initial(), (0, 0, 0), dt=0, gyro_std=0, bias_walk_std=0)
    with pytest.raises(ValueError, match="noise"):
        predict(_initial(), (0, 0, 0), dt=1, gyro_std=-1, bias_walk_std=0)
    with pytest.raises(ValueError, match="nonzero"):
        observe_vector(_initial(), world=(0, 0, 0), body=(1, 0, 0), std=1)
    with pytest.raises(ValueError, match="standard deviation"):
        observe_attitude(_initial(), (1, 0, 0, 0), std=0)


@pytest.mark.parametrize("method", ["van_loan", "closed_form", _NUMBA])
def test_zero_rate_integrates_bias_noise(method: Propagation) -> None:
    t = 0.7
    density = 0.003
    walk = 0.002
    state = State((1, 0, 0, 0), (0, 0, 0), np.zeros((6, 6)))
    p = predict(
        state,
        (0, 0, 0),
        dt=t,
        gyro_std=density / np.sqrt(t),
        bias_walk_std=walk,
        method=method,
    ).covariance
    assert_allclose(p[:3, :3], np.eye(3) * (density**2 * t + walk**2 * t**3 / 3))
    assert_allclose(p[:3, 3:], -np.eye(3) * walk**2 * t**2 / 2)
    assert_allclose(p[3:, 3:], np.eye(3) * walk**2 * t)
    assert_allclose(p, p.T, atol=1e-18)


@pytest.mark.parametrize("method", ["van_loan", "closed_form", _NUMBA])
def test_exact_prediction_against_independent_covariance_ode(
    method: Propagation,
) -> None:
    dt = 0.23
    rate = np.array([2.0, -1.0, 5.0])
    gyro_std = 0.13
    walk = 0.03
    a = np.random.default_rng(89).normal(size=(6, 6))
    state = State((1, 0, 1, 0), (0.25, -0.5, 0.1), a @ a.T)
    gyro = rate + state.bias
    # Build each column by the local error dynamics directly, independently
    # of the implementation's skew matrix and block exponential.
    f = np.zeros((6, 6))
    f[:3, :3] = np.column_stack([np.cross(e, rate) for e in np.eye(3)])
    f[:3, 3:] = -np.eye(3)
    q = np.diag([gyro_std**2 * dt] * 3 + [walk**2] * 3)

    def derivative(time: float, flat: np.ndarray) -> np.ndarray:
        p = flat.reshape(6, 6)
        return (f @ p + p @ f.T + q).ravel()

    integration = solve_ivp(
        derivative, (0.0, dt), state.covariance.ravel(), rtol=1e-12, atol=1e-14
    )
    assert integration.success
    exact = predict(
        state, gyro, dt=dt, gyro_std=gyro_std, bias_walk_std=walk, method=method
    )
    default = predict(state, gyro, dt=dt, gyro_std=gyro_std, bias_walk_std=walk)
    assert exact.attitude == default.attitude
    assert exact.bias == default.bias == state.bias
    assert_allclose(
        exact.covariance, integration.y[:, -1].reshape(6, 6), atol=1e-10, rtol=1e-10
    )
    assert np.linalg.eigvalsh(exact.covariance)[0] > 0


@pytest.mark.parametrize(
    "angle",
    [0.0, 1e-12, 1e-6, 1e-4, 0.249999, 0.25, 0.250001, 1.8, np.pi, 2 * np.pi, 9.0],
)
@pytest.mark.parametrize("walk", [0.0, 0.2])
@pytest.mark.parametrize("method", ["closed_form", _NUMBA])
def test_closed_form_matches_van_loan_over_turns(
    angle: float, walk: float, method: Propagation
) -> None:
    # Check a correlated prior and isolate process noise with a zero prior.
    a = np.random.default_rng(4).normal(size=(6, 6))
    dt = 0.375
    gyro = np.array([2.0, -3.0, 6.0]) * (angle / (7 * dt))
    for prior in (a @ a.T, np.zeros((6, 6))):
        state = State((1, 0, 0, 0), (0, 0, 0), prior)
        reference = predict(
            state, gyro, dt=dt, gyro_std=0.0, bias_walk_std=walk, method="van_loan"
        )
        actual = predict(
            state, gyro, dt=dt, gyro_std=0.0, bias_walk_std=walk, method=method
        )
        assert actual.attitude == reference.attitude
        scale = np.linalg.norm(reference.covariance)
        assert np.linalg.norm(actual.covariance - reference.covariance) <= 1e-12 * scale
        assert np.linalg.eigvalsh(actual.covariance)[0] >= -1e-14 * scale


def test_vector_gate_includes_radial_noise_and_accepts_boundary() -> None:
    state = _initial()
    axis = (0, 0, 1)
    # A radial error has no attitude sensitivity. Its variance is R alone.
    body = (0, 0, 3)
    assert observe_vector(state, world=axis, body=body, std=1, max_nis=3.99) is state
    accepted = observe_vector(state, world=axis, body=body, std=1, max_nis=4)
    ungated = observe_vector(state, world=axis, body=body, std=1)
    assert accepted is not state
    assert_allclose(accepted.covariance, ungated.covariance)
    assert observe_vector(state, world=axis, body=axis, std=1, max_nis=0) is not state


def test_vector_gate_respects_correlated_prior_and_recovers() -> None:
    p = np.eye(6)
    p[0, 1] = p[1, 0] = 0.75
    state = State((1, 0, 0, 0), (0, 0, 0), p)
    axis = (0, 0, 1)
    # In the xy plane S has diagonal 2 and off-diagonal -0.75.
    # Parallel and antiparallel residual components give NIS 1.6 and 8/11.
    bad = observe_vector(state, world=axis, body=(1, 1, 1), std=1, max_nis=1)
    assert bad is state
    good = observe_vector(bad, world=axis, body=(1, -1, 1), std=1, max_nis=1)
    expected = observe_vector(state, world=axis, body=(1, -1, 1), std=1)
    assert_allclose(good.attitude, expected.attitude)
    assert_allclose(good.covariance, expected.covariance)


def test_attitude_gate_uses_local_axes_and_quaternion_sign_equivalence() -> None:
    state = State((1, 1, 0, 0), (0, 0, 0), np.diag([1.0, 4.0, 0.1, 1.0, 1.0, 1.0]))
    # Body y rotates onto world z. A one-radian local y error has NIS 1/5.
    measured = _rotation(state.attitude) * Rotation.from_rotvec([0.0, 1.0, 0.0])
    x, y, z, w = measured.as_quat()
    for q in ((w, x, y, z), (-w, -x, -y, -z)):
        assert observe_attitude(state, q, std=1, max_nis=0.19) is state
        accepted = observe_attitude(state, q, std=1, max_nis=0.21)
        assert_allclose(accepted.attitude, observe_attitude(state, q, std=1).attitude)


@pytest.mark.parametrize("limit", [-1.0, np.nan, np.inf])
def test_gate_requires_finite_nonnegative_threshold(limit: float) -> None:
    state = _initial()
    with pytest.raises(ValueError, match="max_nis"):
        observe_attitude(state, state.attitude, std=1, max_nis=limit)
    with pytest.raises(ValueError, match="max_nis"):
        observe_vector(state, world=(1, 0, 0), body=(1, 0, 0), std=1, max_nis=limit)


def test_static_collinear_aiding_leaves_axial_angle_and_bias_unobserved() -> None:
    axis = np.array([1.0, 2.0, -2.0]) / 3
    aided = free = _initial()
    for _ in range(10):
        free = predict(free, (0, 0, 0), dt=0.1, gyro_std=0, bias_walk_std=0)
        aided = predict(aided, (0, 0, 0), dt=0.1, gyro_std=0, bias_walk_std=0)
        for vector in (axis, -2 * axis):
            aided = observe_vector(aided, world=vector, body=vector, std=0.1)
    # The unobservable subspace retains even the angle/bias cross covariance.
    basis = np.kron(np.eye(2), axis)
    assert_allclose(basis @ aided.covariance, basis @ free.covariance, atol=1e-14)
    other = (0, 0, 1)
    both = observe_vector(aided, world=other, body=other, std=0.1)
    for direction in basis:
        assert (
            direction @ both.covariance @ direction
            < direction @ aided.covariance @ direction
        )


def test_rejected_field_spike_matches_a_missing_sample() -> None:
    state = _initial()
    up = (0, 0, 1)
    field = (1, 0, 0)
    for _ in range(10):
        state = predict(state, (0, 0, 0), dt=0.1, gyro_std=0.01, bias_walk_std=0.001)
        state = observe_vector(state, world=up, body=up, std=0.01)
        state = observe_vector(state, world=field, body=field, std=0.01)

    prior = predict(state, (0, 0, 0), dt=0.1, gyro_std=0.01, bias_walk_std=0.001)
    spike = (0, 1, 0)
    gated = observe_vector(prior, world=field, body=spike, std=0.01, max_nis=12)
    ungated = observe_vector(prior, world=field, body=spike, std=0.01)
    assert gated is prior
    assert _rotation(ungated.attitude).magnitude() > 0.1
    assert abs(ungated.bias[2]) > 0.01
    recovered = observe_vector(gated, world=field, body=field, std=0.01, max_nis=12)
    assert recovered is not gated
    assert_allclose(recovered.attitude, prior.attitude)
    assert_allclose(recovered.bias, prior.bias)
    assert recovered.covariance[2, 2] < prior.covariance[2, 2]
