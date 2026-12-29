"""Independent fixed-gravity inertial filter checks."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import solve_ivp
from scipy.spatial.transform import Rotation

from quatops_estimation import eskf, mekf


def _initial() -> eskf.State:
    rng = np.random.default_rng(33)
    a = rng.normal(size=(15, 15))
    return eskf.State(
        position=(1.0, -2.0, 3.0),
        velocity=(2.0, 0.0, -1.0),
        attitude=(1.0, 0.3, -0.5, 0.1),
        accel_bias=(0.1, 0.3, -0.2),
        gyro_bias=(-0.11, 0.21, 0.35),
        covariance=a @ a.T / 100 + 0.01 * np.eye(15),
    )


def _rotation(state: eskf.State) -> Rotation:
    w, x, y, z = state.attitude
    return Rotation.from_quat([x, y, z, w])


def _step(state: eskf.State, method: eskf.Propagation) -> eskf.State:
    return eskf.predict(
        state,
        accel=(2.1, -0.7, 8.8),
        gyro=(0.39, 0.01, 1.35),
        gravity=(0.0, 0.0, -9.81),
        dt=0.23,
        accel_std=0.4,
        gyro_std=0.07,
        accel_walk_std=0.02,
        gyro_walk_std=0.003,
        method=method,
    )


@pytest.mark.parametrize("method", ["sola", "van_loan"])
def test_start_axes_gravity_bias_and_right_composition(
    method: eskf.Propagation,
) -> None:
    prior = _initial()
    post = _step(prior, method)
    r = _rotation(prior)
    a = r.apply([2.0, -1.0, 9.0]) + [0.0, 0.0, -9.81]
    expected = r * Rotation.from_rotvec(np.array([0.5, -0.2, 1.0]) * 0.23)
    assert_allclose(_rotation(post).as_matrix(), expected.as_matrix(), atol=1e-14)
    assert_allclose(post.velocity, prior.velocity + a * 0.23)
    assert_allclose(
        post.position,
        prior.position + np.asarray(prior.velocity) * 0.23 + a * 0.23**2 / 2,
    )
    assert post.accel_bias == prior.accel_bias
    assert post.gyro_bias == prior.gyro_bias


@pytest.mark.parametrize("method", ["sola", "van_loan"])
def test_dense_covariance_against_error_dynamics(method: eskf.Propagation) -> None:
    prior = _initial()
    r = _rotation(prior)
    rate = np.array([0.5, -0.2, 1.0])
    dt = 0.23

    def dynamics(error: np.ndarray) -> np.ndarray:
        _, dv, angle, ba, bg = error.reshape(5, 3)
        da = r.apply(np.cross(angle, [2.0, -1.0, 9.0]) - ba)
        return np.concatenate([dv, da, np.cross(angle, rate) - bg, np.zeros(6)])

    f = np.column_stack([dynamics(e) for e in np.eye(15)])
    q = np.diag(np.repeat([0.0, 0.4**2 * dt, 0.07**2 * dt, 0.02**2, 0.003**2], 3))
    if method == "van_loan":

        def derivative(t: float, flat: np.ndarray) -> np.ndarray:
            p = flat.reshape(15, 15)
            return (f @ p + p @ f.T + q).ravel()

        solution = solve_ivp(
            derivative,
            (0, dt),
            prior.covariance.ravel(),
            method="DOP853",
            rtol=1e-12,
            atol=1e-14,
        )
        assert solution.success
        expected = solution.y[:, -1].reshape(15, 15)
    else:
        phi = np.eye(15) + dt * f
        phi[6:9, 6:9] = Rotation.from_rotvec(-dt * rate).as_matrix()
        expected = phi @ prior.covariance @ phi.T + q * dt
    actual = _step(prior, method)
    assert_allclose(actual.covariance, expected, rtol=1e-10, atol=1e-13)
    assert np.linalg.eigvalsh(actual.covariance)[0] > 0


@pytest.mark.parametrize("start", [0, 3, 6])
def test_injection_cross_blocks_and_numerical_reset(start: int) -> None:
    state = _initial()
    prior = state.covariance
    base = _rotation(state)
    residual = np.array([0.13, -0.09, 0.18])
    std = 0.1

    def update(limit: float | None) -> eskf.State:
        if start == 0:
            return eskf.observe_position(
                state, state.position + residual, std=std, max_nis=limit
            )
        if start == 3:
            return eskf.observe_velocity(
                state, state.velocity + residual, std=std, max_nis=limit
            )
        x, y, z, w = (base * Rotation.from_rotvec(residual)).as_quat()
        return eskf.observe_attitude(state, (-w, -x, -y, -z), std=std, max_nis=limit)

    assert update(0) is state
    actual = update(None)
    # Independent information-form posterior in the original tangent.
    h = np.eye(15)[start : start + 3]
    posterior = np.linalg.inv(np.linalg.inv(prior) + h.T @ h / std**2)
    delta = posterior @ h.T @ residual / std**2
    assert_allclose(actual.position, state.position + delta[:3])
    assert_allclose(actual.velocity, state.velocity + delta[3:6])
    assert_allclose(actual.accel_bias, state.accel_bias + delta[9:12])
    assert_allclose(actual.gyro_bias, state.gyro_bias + delta[12:])
    turn = Rotation.from_rotvec(delta[6:9])
    assert_allclose(_rotation(actual).as_matrix(), (base * turn).as_matrix())

    def reset(d: np.ndarray) -> np.ndarray:
        return (turn.inv() * Rotation.from_rotvec(delta[6:9] + d)).as_rotvec()

    eps = 1e-6
    g = np.eye(15)
    g[6:9, 6:9] = np.column_stack(
        [(reset(d) - reset(-d)) / (2 * eps) for d in eps * np.eye(3)]
    )
    assert_allclose(actual.covariance, g @ posterior @ g.T, atol=1e-10)


def test_snapshot_and_invalid_inputs() -> None:
    p = np.eye(15)
    state = replace(_initial(), covariance=p)
    p[:] = 0
    assert_allclose(state.covariance, np.eye(15))
    assert not state.covariance.flags.writeable
    for bad in (np.eye(6), -np.eye(15), np.triu(np.ones((15, 15)))):
        with pytest.raises(ValueError):
            replace(state, covariance=bad)
    with pytest.raises(ValueError, match="finite"):
        replace(state, gyro_bias=(0, 0, np.nan))
    with pytest.raises(ValueError, match="positive"):
        eskf.observe_velocity(state, (0, 0, 0), std=0)
    with pytest.raises(ValueError, match="finite"):
        eskf.observe_position(state, (0, 0, np.inf), std=1)


@pytest.mark.parametrize("method", ["sola", "van_loan"])
def test_balanced_gravity_and_attitude_subsystem(method: eskf.Propagation) -> None:
    state = _initial()
    gravity = np.array([0.0, 0.0, -9.81])
    force = _rotation(state).inv().apply(-gravity)
    indices = [6, 7, 8, 12, 13, 14]
    attitude = mekf.State(
        state.attitude, state.gyro_bias, state.covariance[np.ix_(indices, indices)]
    )
    gyro = (0.1, -0.3, 0.4)
    step = eskf.predict(
        state,
        accel=force + state.accel_bias,
        gyro=gyro,
        gravity=gravity,
        dt=0.1,
        accel_std=0.1,
        gyro_std=0.2,
        accel_walk_std=0.001,
        gyro_walk_std=0.002,
        method=method,
    )
    reference = mekf.predict(
        attitude,
        gyro,
        dt=0.1,
        gyro_std=0.2,
        bias_walk_std=0.002,
        method=method,
    )
    assert_allclose(step.velocity, state.velocity, atol=1e-14)
    assert_allclose(step.position, state.position + 0.1 * np.asarray(state.velocity))
    assert_allclose(step.attitude, reference.attitude)
    assert_allclose(
        step.covariance[np.ix_(indices, indices)], reference.covariance, atol=1e-14
    )


@pytest.mark.parametrize(
    "dt,walk", [(0.0, 0.0), (np.inf, 0.0), (1.0, -0.01), (1.0, np.nan)]
)
def test_prediction_rejects_invalid_step_or_walk(dt: float, walk: float) -> None:
    with pytest.raises(ValueError, match="finite"):
        eskf.predict(
            _initial(),
            accel=(0, 0, 0),
            gyro=(0, 0, 0),
            gravity=(0, 0, 0),
            dt=dt,
            accel_std=0.0,
            gyro_std=0.0,
            accel_walk_std=walk,
            gyro_walk_std=0.0,
        )


def _rest(p: np.ndarray) -> eskf.State:
    return eskf.State(
        position=(0, 0, 0),
        velocity=(0, 0, 0),
        attitude=(1, 0, 0, 0),
        accel_bias=(0, 0, 0),
        gyro_bias=(0, 0, 0),
        covariance=p,
    )


def _accelerate(
    state: eskf.State,
    prior: eskf.AccelerationPrior | None,
    method: eskf.Propagation = "sola",
    std: float = 1.0,
) -> eskf.State:
    return eskf.predict(
        state,
        accel=(0, 0, 0),
        gyro=(0, 0, 0),
        gravity=(0, 0, 0),
        dt=1.0,
        accel_std=std,
        gyro_std=0.0,
        accel_walk_std=0.0,
        gyro_walk_std=0.0,
        method=method,
        prior=prior,
    )


@pytest.mark.parametrize("method", ["sola", "van_loan"])
def test_independent_acceleration_conditioning_matches_joint_gaussian(
    method: eskf.Propagation,
) -> None:
    # For one axis, estimate [acceleration, bias] from an independent
    # acceleration prior and the single noisy observation a + b = 0.
    p = np.zeros((15, 15))
    p[9, 9] = 2.0
    prior = eskf.AccelerationPrior(acceleration=(1.0, 0.0, 0.0), std=2.0)
    state = _accelerate(_rest(p), prior, method)
    precision = np.diag([1 / 4, 1 / 2]) + np.ones((2, 2))
    posterior = np.linalg.inv(precision)
    mean = posterior @ [1 / 4, 0]
    assert_allclose([state.velocity[0], state.accel_bias[0]], mean)
    assert_allclose(state.position[0], mean[0] / 2)
    assert_allclose(state.covariance[np.ix_([3, 9], [3, 9])], posterior)


@pytest.mark.parametrize("method", ["sola", "van_loan"])
def test_exact_ramp_uses_start_acceleration_and_integrated_jerk(
    method: eskf.Propagation,
) -> None:
    prior = eskf.AccelerationPrior(
        acceleration=(2.0, 0.0, 0.0), jerk=(0.0, 6.0, 0.0), std=0.0
    )
    state = _accelerate(_rest(np.zeros((15, 15))), prior, method)
    assert_allclose(state.position, [1.0, 1.0, 0.0])
    assert_allclose(state.velocity, [2.0, 3.0, 0.0])
    assert_allclose(state.covariance, 0.0)


def test_rejected_prior_discards_jerk_and_preserves_imu_prediction() -> None:
    state = _initial()
    prior = eskf.AccelerationPrior(
        acceleration=(100.0, 0.0, 0.0), jerk=(0.0, 60.0, 0.0), std=0.1, max_nis=10.0
    )
    expected = _accelerate(state, None)
    actual = _accelerate(state, prior)
    assert actual.position == expected.position
    assert actual.velocity == expected.velocity
    assert actual.attitude == expected.attitude
    assert actual.accel_bias == expected.accel_bias
    assert actual.gyro_bias == expected.gyro_bias
    assert_allclose(actual.covariance, expected.covariance, rtol=0, atol=0)


def test_prior_validation_and_conflicting_exact_inputs() -> None:
    prior = eskf.AccelerationPrior(acceleration=(0.0, 0.0, 0.0), std=0.0)
    with pytest.raises(ValueError, match="both"):
        _accelerate(_initial(), prior, std=0.0)
    for value in (-1.0, np.inf, np.nan):
        with pytest.raises(ValueError, match="std"):
            replace(prior, std=value)
        with pytest.raises(ValueError, match="max_nis"):
            replace(prior, max_nis=value)
    with pytest.raises(ValueError, match="finite"):
        replace(prior, jerk=(0.0, np.nan, 0.0))


def test_static_translation_aiding_cannot_resolve_yaw_or_vertical_gyro_bias() -> None:
    state = _rest(np.eye(15))
    for _ in range(10):
        state = eskf.predict(
            state,
            accel=(0, 0, 9.81),
            gyro=(0, 0, 0),
            gravity=(0, 0, -9.81),
            dt=0.1,
            accel_std=0.1,
            gyro_std=0.0,
            accel_walk_std=0.0,
            gyro_walk_std=0.0,
            prior=eskf.AccelerationPrior(acceleration=(0.0, 0.0, 0.0), std=0.01),
        )
        state = eskf.observe_position(state, (0, 0, 0), std=0.01)
        state = eskf.observe_velocity(state, (0, 0, 0), std=0.01)
    yaw = np.ix_([8, 14], [8, 14])
    # Free yaw = initial yaw - one second of gyro bias.
    assert_allclose(state.covariance[yaw], [[2.0, -1.0], [-1.0, 1.0]])
    assert state.covariance[6, 6] < 0.1
    anchored = eskf.observe_attitude(state, (1, 0, 0, 0), std=0.01)
    assert anchored.covariance[8, 8] < 0.001
    assert anchored.covariance[14, 14] < 1.0


def test_velocity_reacquisition_with_large_position_cross_covariance() -> None:
    # Three shared error sources dominate after long unaided propagation.
    factors = np.random.default_rng(52).normal(size=(15, 3))
    factors[:3] *= 100
    factors[6:] *= 1e-3
    p = 1e5 * (factors @ factors.T) + np.eye(15)
    post = eskf.observe_velocity(_rest(p), (0, 0, 0), std=0.05)
    assert np.array_equal(post.covariance, post.covariance.T)
    assert np.linalg.eigvalsh(post.covariance)[0] > 0
    # Reference in information form via Woodbury, avoiding inversion of p.
    precision = np.eye(15) - factors @ np.linalg.solve(
        factors.T @ factors + np.eye(3) / 1e5, factors.T
    )
    precision[3:6, 3:6] += np.eye(3) / 0.05**2
    assert_allclose(post.covariance, np.linalg.inv(precision), rtol=1e-7, atol=1e-8)
