"""Independent references for conditional cubature and the Davis lift."""

from dataclasses import replace
from functools import partial
from math import sqrt

import numpy as np
import pytest
from numpy.testing import assert_allclose

from quatops_estimation import eskf, filtering, motion
from quatops_estimation.aerodynamics import Aerodynamics
from quatops_estimation.filtering import RootState
from quatops_estimation.imm import Bank, Mode
from quatops_estimation.inference import Partition


def _state() -> eskf.State:
    return eskf.State(
        position=(0.0, 0.0, 0.0),
        velocity=(4.0, 1.0, 0.0),
        attitude=(1.0, 0.0, 0.0, 0.0),
        gyro_bias=(0.0, 0.0, 0.0),
        accel_bias=(0.0, 0.0, 0.0),
        covariance=np.eye(15) * 0.01,
    )


@pytest.mark.parametrize("axis", [0, 3])
def test_davis_two_state_example(axis: int) -> None:
    pair = np.ix_([axis, 1], [axis, 1])
    p = np.eye(15)
    p[pair] = [[4, 2], [2, 3]]
    nav = replace(_state(), velocity=(0.0, 0.0, 0.0), covariance=p)
    calls = []

    def expected(s: eskf.Nominal) -> tuple[float, float, float]:
        calls.append(s)
        return ((s.velocity if axis else s.position)[0], 0.0, 0.0)

    result = filtering.observe(
        RootState.from_state(nav),
        (1.0, 0.0, 0.0),
        expected=expected,
        std=1.0,
        algorithm="ckf",
        active_axes=(axis,),
    ).full()
    assert len(calls) == 2
    assert_allclose(result.coordinates(nav.attitude)[[axis, 1]], [0.8, 0.4])
    assert_allclose(result.covariance[pair], [[0.8, 0.4], [0.4, 2.2]])
    assert_allclose(result.covariance[9:, 9:], np.eye(6), atol=1e-14)


def test_permuted_coordinates_equal_joint_linear_update() -> None:
    a = np.random.default_rng(123).normal(size=(15, 15)) * 0.02
    nav = replace(_state(), covariance=a @ a.T)

    def observation(s: eskf.Nominal) -> np.ndarray:
        return np.subtract(s.position, s.velocity)

    h = np.eye(3, 15) - np.eye(3, 15, k=3)
    kwargs = partial(
        filtering.observe, nav, (-3.0, 2.0, 1.0), expected=observation, std=0.2
    )
    ref = kwargs(jacobian=h)
    post = kwargs(algorithm="ckf", active_axes=(4, 2, 5, 1, 3, 0))
    assert_allclose(
        post.coordinates(ref.attitude), ref.coordinates(ref.attitude), atol=1e-14
    )
    assert_allclose(post.covariance, ref.covariance, atol=1e-14)
    for axes in ((), (3, 3), (-1,), (15,)):
        with pytest.raises(ValueError):
            kwargs(algorithm="ckf", active_axes=axes)


@pytest.mark.parametrize(
    "air",
    [
        Aerodynamics.csac(coefficient=0.02, density=1.2),
        Aerodynamics.cvac(
            frame="cartesian", coefficient=(-0.02, 0.01, 0.0), density=1.2
        ),
        Aerodynamics.cvac(frame="vtc", coefficient=(-0.02, 0.01, 0.0), density=1.2),
    ],
)
def test_conditional_world_moments_and_update(air: Aerodynamics) -> None:
    # Independent conditional Gaussian reference using a Schur complement.
    count = 1 if air.representation == "scalar" else 3
    nav = air.initialize(
        _state().with_residual_acceleration(std=0.2), prior=np.eye(count)
    )
    n = nav.dimension
    rng = np.random.default_rng(87)
    a = rng.normal(size=(n, n)) * 0.015
    p = a @ a.T + np.eye(n) * 0.001
    nav = replace(nav, covariance=p)
    regression = np.linalg.solve(p[3:6, 3:6], p[3:6]).T
    conditional = p - regression @ p[3:6]
    offsets = sqrt(3) * np.linalg.cholesky(p[3:6, 3:6]).T
    values = []
    second = np.zeros((9, 9))
    cross = np.zeros((n, 9))
    for dv in np.vstack([offsets, -offsets]):
        dx = regression @ dv
        x = nav.plus(dx)
        y = np.concatenate([x.position, x.velocity, air.acceleration(x)])
        values.append(y)
        # Differentiate only along conditionally affine axes by unit differences.
        h = np.zeros((9, n))
        h[:6, :6] = np.eye(6)
        for j in range(15, n):
            changed = x.plus(np.eye(n)[j])
            h[6:, j] = air.acceleration(changed) - y[6:]
        second += (np.outer(y, y) + h @ conditional @ h.T) / 6
        cross += (np.outer(dx, y) + conditional @ h.T) / 6
    mean = np.mean(values, axis=0)
    expected = second - np.outer(mean, mean)
    projected = filtering.project(nav, model=air, frame="world", algorithm="hybrid")
    assert_allclose(projected.acceleration, mean[6:], atol=1e-14)
    assert_allclose(projected.covariance, expected, atol=1e-13)
    # Zero innovation eliminates tangent reset from the covariance oracle.
    post = filtering.observe_acceleration(
        nav, mean[6:], model=air, frame="world", std=0.2
    )
    innovation = expected[6:, 6:] + 0.04 * np.eye(3)
    assert_allclose(
        post.covariance,
        p - cross[:, 6:] @ np.linalg.solve(innovation, cross[:, 6:].T),
        atol=1e-13,
    )


def test_body_measurement_and_uncertainty_at_fixed_flow() -> None:
    air = Aerodynamics.csac(coefficient=0.1, density=1.0)
    nav = air.initialize(
        replace(
            _state(),
            velocity=(2.0, 0.0, 0.0),
            attitude=(sqrt(0.5), 0.0, 0.0, sqrt(0.5)),
            covariance=np.zeros((15, 15)),
        ),
        prior=np.array([[0.01]]),
    )
    track = RootState.from_state(nav)
    measured = (0.0, 0.8, 0.0)
    assert (
        filtering.observe_acceleration(
            track, measured, model=air, frame="body", std=0.2, max_nis=0.01
        )
        is track
    )
    post = filtering.observe_acceleration(
        track, measured, model=air, frame="body", std=0.2
    ).full()
    assert_allclose(post.parameters["drag"], 0.18)
    assert_allclose(post.covariance[-1, -1], 0.002, atol=1e-14)


def test_hybrid_prediction_preserves_all_linear_rows() -> None:
    air = Aerodynamics.csac(coefficient=0.0, density=0.0)
    rng = np.random.default_rng(57)
    a = rng.normal(size=(15, 15)) * 0.03
    state = replace(_state(), covariance=a @ a.T)
    ref = eskf.predict_motion(
        state,
        model=motion.free_chain,
        dt=0.2,
        gyro=(0.1, 0.2, 0.3),
        gyro_std=0.01,
        gyro_walk_std=0.002,
        accel_walk_std=0.02,
    )
    root = filtering.predict(
        RootState.from_state(state),
        model=air,
        algorithm="hybrid",
        dt=0.2,
        gyro=(0.1, 0.2, 0.3),
        gyro_std=0.01,
        gyro_walk_std=0.002,
        accel_walk_std=0.02,
    ).full()
    assert_allclose(root.position, ref.position, atol=1e-14)
    assert_allclose(root.covariance, ref.covariance, atol=1e-14)
    bank = Bank(
        modes=(
            Mode(
                name="scalar",
                state=state,
                model=air,
                probability=1.0,
                algorithm="hybrid",
                square_root=True,
            ),
        )
    )
    result = bank.predict(
        transition=[[1.0]],
        dt=0.2,
        gyro=(0.1, 0.2, 0.3),
        gyro_std=0.01,
        gyro_walk_std=0.002,
        accel_walk_std=0.02,
    )
    assert_allclose(result.estimate().covariance, ref.covariance, atol=1e-14)
    assert_allclose(result.project(frame="world").acceleration, 0.0)


@pytest.mark.parametrize(
    "air",
    [
        Aerodynamics.csac(coefficient=0.02, density=1.2),
        Aerodynamics.cvac(frame="vtc", coefficient=(-0.02, 0.01, 0.0), density=1.2),
    ],
)
def test_hybrid_rk4_matches_independent_marginal_rule(air: Aerodynamics) -> None:
    count = 1 if air.representation == "scalar" else 3
    state = air.initialize(
        _state().with_residual_acceleration(std=0.3), prior=np.eye(count) * 1e-4
    )
    n = state.dimension
    a = np.random.default_rng(302).normal(size=(n, n)) * 0.006
    p = a @ a.T + state.covariance
    state = replace(state, covariance=p)
    idx = [3, 4, 5, *range(15, n)]
    # Conditional mean lift via a solve on the active marginal only.
    marginal = p[np.ix_(idx, idx)]
    lift = np.linalg.solve(marginal, p[idx]).T
    conditional = p - lift @ p[idx]
    offsets = sqrt(len(idx)) * np.linalg.cholesky(marginal).T
    draws = []
    for d in np.vstack([offsets, -offsets]):
        delta = lift @ d
        step = air(state.plus(delta), 0.3)
        draws.append(np.concatenate([step.position, step.velocity, delta[9:]]))
    ref = np.array(draws)
    expected = ref.mean(axis=0)
    scatter = (ref - expected).T @ (ref - expected) / len(ref)
    axes = [*range(6), *range(9, n)]
    conditional[3:6] = 0.0
    conditional[:, 3:6] = 0.0
    result = filtering.predict(
        state,
        model=air,
        algorithm="hybrid",
        gyro=(0.0, 0.0, 0.0),
        dt=0.3,
        gyro_std=0.0,
        gyro_walk_std=0.0,
        accel_walk_std=0.0,
    )
    assert_allclose([*result.position, *result.velocity], expected[:6], atol=1e-13)
    assert_allclose(
        result.covariance[np.ix_(axes, axes)],
        scatter + conditional[np.ix_(axes, axes)],
        atol=1e-13,
    )


def test_body_projection_integrates_attitude_and_speed_conditionally() -> None:
    # A random yaw rotates known drag and its independent coefficient error.
    # Four of twelve body points are displaced along yaw or x velocity.
    air = Aerodynamics.csac(coefficient=0.1, density=1.0)
    p = np.zeros((15, 15))
    p[8, 8] = 0.04
    p[3, 3] = 0.25
    nav = air.initialize(
        replace(_state(), velocity=(3.0, 0.0, 0.0), covariance=p),
        prior=np.array([[0.0025]]),
    )
    body = filtering.project(nav, model=air, frame="body", algorithm="hybrid")
    angle = sqrt(6) * 0.2
    speed = sqrt(6) * 0.5
    magnitude = (
        8 * 9 + 2 * 9 * np.cos(angle) + (3 + speed) ** 2 + (3 - speed) ** 2
    ) / 12
    assert_allclose(body.acceleration, [-0.1 * magnitude, 0.0, 0.0], atol=1e-13)
    assert_allclose(
        body.covariance[7, 7], (0.1**2 + 0.0025) * 81 * np.sin(angle) ** 2 / 6
    )


def test_hybrid_requires_declared_partition() -> None:
    with pytest.raises(TypeError, match="partition"):
        Mode(
            name="coast",
            model=motion.FreeChain(),
            state=_state(),
            probability=1.0,
            algorithm="hybrid",
        )


class _Coasting(motion.FreeChain):
    def prediction_partition(self, state: eskf.Nominal) -> Partition:
        return Partition(nonlinear=(4,), linear=(0, 1, 2, 3, *range(5, 15)))

    def projection_partition(self, state: eskf.Nominal, *, body: bool) -> Partition:
        return Partition(nonlinear=(6, 7, 8), linear=tuple(range(6)))


def test_non_aerodynamic_hybrid_mode() -> None:
    state = _state()
    model = _Coasting()
    mode = Mode(
        name="coast", model=model, state=state, probability=1.0, algorithm="hybrid"
    )
    bank = Bank(modes=(mode,)).predict(
        transition=np.ones((1, 1)),
        dt=0.5,
        gyro=(0, 0, 0),
        gyro_std=0,
        gyro_walk_std=0,
        accel_walk_std=0,
    )
    result = bank.project(frame="world")
    assert_allclose(result.position, [2, 0.5, 0], atol=1e-14)
    assert_allclose(result.covariance[:3, :3], np.eye(3) * 0.0125, atol=1e-14)
