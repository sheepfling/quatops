"""Independent projection, transform and square-root checks."""

from dataclasses import replace
from math import sqrt
from typing import get_args

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from quatops.python import hamilton
from quatops_estimation import eskf, filtering, mekf, motion
from quatops_estimation.aerodynamics import Aerodynamics
from quatops_estimation.filtering import Algorithm, RootState
from quatops_estimation.imm import Bank, Mode


def _nav() -> eskf.State:
    return eskf.State(
        position=(1.0, 2.0, 3.0),
        velocity=(4.0, 0.0, 0.0),
        attitude=(sqrt(0.5), 0.0, 0.0, sqrt(0.5)),
        accel_bias=(0.0, 0.0, 0.0),
        gyro_bias=(0.0, 0.0, 0.0),
        covariance=np.zeros((15, 15)),
    )


def _step[T: (eskf.State, RootState)](
    state: T, model: eskf.MotionModel, algorithm: Algorithm
) -> T:
    return filtering.predict(
        state,
        model=model,
        dt=0.25,
        gyro=(0.0, 0.0, 0.2),
        gyro_std=0.003,
        gyro_walk_std=0.001,
        accel_walk_std=0.002,
        algorithm=algorithm,
    )


@pytest.mark.parametrize("algorithm", get_args(Algorithm.__value__))
def test_linear_limit_and_singular_factors(algorithm: Algorithm) -> None:
    state = replace(
        _nav(), covariance=np.diag([1.0, 2.0, 3.0, 0.2, 0.3, 0.4] + [0.0] * 9)
    )
    model = motion.FreeChain()
    reference = eskf.predict_motion(
        state,
        model=model,
        dt=0.25,
        gyro=(0.0, 0.0, 0.2),
        gyro_std=0.003,
        gyro_walk_std=0.001,
        accel_walk_std=0.002,
    )
    measured = (2.0, 3.0, 5.0)
    expected = eskf.observe_position(reference, measured, std=0.2)

    def check[T: (eskf.State, RootState)](prior: T) -> None:
        pred = _step(prior, model, algorithm)
        post = filtering.observe(
            pred, measured, expected=lambda s: s.position, std=0.2, algorithm=algorithm
        )
        if isinstance(post, RootState):
            assert np.allclose(np.triu(post.factor, 1), 0.0)
            assert not post.factor.flags.writeable
            result = post.full()
        else:
            result = post
        assert_allclose(
            result.coordinates(expected.attitude),
            expected.coordinates(expected.attitude),
            atol=1e-13,
        )
        assert_allclose(result.covariance, expected.covariance, atol=1e-13)
        assert filtering.observe_position(pred, measured, std=0.2, max_nis=0.0) is pred

    check(state)
    check(RootState.from_state(state))


@pytest.mark.parametrize("algorithm", get_args(Algorithm.__value__))
def test_cvac_joint_prediction_and_vector_observation(algorithm: Algorithm) -> None:
    model = Aerodynamics.cvac(
        frame="vtc", coefficient=(-0.02, 0.01, 0.005), density=1.1
    )
    rng = np.random.default_rng(30)
    x = rng.normal(size=(15, 15)) * 0.003
    state = model.initialize(
        replace(_nav(), covariance=x @ x.T), prior=np.eye(3) * 1e-6
    )
    x1 = _step(state, model, algorithm)
    x2 = _step(RootState.from_state(state), model, algorithm)

    def body_field(s: eskf.Nominal) -> hamilton.Vector:
        return hamilton.rotate(hamilton.conjugate(s.attitude), (1.0, 0.0, 0.0))

    measurement = (0.1, -1.0, 0.02)
    full = filtering.observe(
        x1, measurement, expected=body_field, std=0.03, algorithm=algorithm
    )
    root = filtering.observe(
        x2, measurement, expected=body_field, std=0.03, algorithm=algorithm
    ).full()
    assert_allclose(
        root.coordinates(full.attitude), full.coordinates(full.attitude), atol=1e-12
    )
    assert_allclose(root.covariance, full.covariance, atol=1e-13)
    assert np.linalg.norm(full.covariance[3:6, 15:]) > 0


def test_cvac_projection_current_coefficients_and_frame() -> None:
    model = Aerodynamics.cvac(
        frame="vtc",
        coefficient=(-0.02, 0.01, 0.0),
        density=2.0,
        wind=(2.0, 0.0, 0.0),
        external_acceleration=(0.0, 0.0, -9.0),
    )
    state = model.initialize(
        _nav().with_residual_acceleration(std=0.1, mean=(0.0, 0.0, 1.0)),
        prior=np.eye(3) * 0.01,
    )
    state = replace(state, parameters={**state.parameters, "vtc_v": -0.1})
    world = filtering.project(state, model=model, frame="world")
    body = filtering.project(RootState.from_state(state), model=model, frame="body")
    assert_allclose(world.acceleration, [-0.8, 0.08, -8.0])
    assert_allclose(body.position, [2.0, -1.0, 3.0])
    assert_allclose(body.velocity, [0.0, -4.0, 0.0], atol=1e-14)
    assert_allclose(body.acceleration, [0.08, 0.8, -8.0])
    assert_allclose(body.covariance[6:, 6:], 0.65 * np.eye(3), atol=1e-10)


def test_project_correlated_local_attitude_and_velocity() -> None:
    d = np.zeros(15)
    d[[0, 4, 8]] = [0.2, 0.3, 0.04]
    state = replace(_nav(), covariance=np.outer(d, d))
    model = motion.QuadraticDrag(coefficient=0.01)
    body = filtering.project(state, model=model, frame="body")

    def ref(t: float) -> np.ndarray:
        r = Rotation.from_euler("z", np.pi / 2 + t * d[8])
        v = state.velocity + t * d[3:6]
        return (
            r.inv()
            .apply([state.position + t * d[:3], v, -0.01 * np.linalg.norm(v) * v])
            .ravel()
        )

    col = (ref(0.0001) - ref(-0.0001)) / 0.0002
    assert_allclose(body.covariance, np.outer(col, col), atol=1e-10)


class _Square(eskf.MotionModel):
    def acceleration(self, state: eskf.Nominal) -> hamilton.Vector:
        return (state.velocity[1] ** 2, 0.0, 0.0)

    def __call__(self, state: eskf.Nominal, dt: float) -> eskf.Translation:
        return eskf.Translation(
            position=state.position,
            velocity=(
                state.velocity[0] + dt * state.velocity[1] ** 2,
                state.velocity[1],
                0.0,
            ),
        )


@pytest.mark.parametrize("algorithm", ["ckf", "ukf"])
def test_jacobian_free_prediction_and_projection(algorithm: Algorithm) -> None:
    p = np.zeros((15, 15))
    p[4, 4] = 0.25
    state = replace(_nav(), covariance=p)
    model = _Square()
    with pytest.raises(ValueError, match="Jacobian"):
        _step(state, model, "ekf")
    post = _step(state, model, algorithm)
    assert_allclose(post.velocity, [4.0625, 0.0, 0.0], atol=1e-14)
    pva = filtering.project(state, model=model, frame="world", algorithm=algorithm)
    assert_allclose(pva.acceleration, [0.25, 0.0, 0.0])
    assert_allclose(
        pva.covariance[6, 6], (0.25**2) * (14 if algorithm == "ckf" else 17)
    )


def test_mixed_algorithms_project_before_marginalizing() -> None:
    nav = _nav()
    a = Mode(name="pv", model=motion.FreeChain(), state=nav, probability=0.5)
    b = Mode(
        name="drag",
        model=motion.QuadraticDrag(coefficient=0.125),
        state=nav,
        probability=0.5,
        algorithm="ckf",
        square_root=True,
    )
    bank = Bank(modes=(a, b))
    projected = bank.project(frame="world")
    assert_allclose(projected.acceleration, [-1.0, 0.0, 0.0])
    assert_allclose(projected.covariance[6, 6], 1.0)
    post = bank.predict(
        transition=np.eye(2),
        dt=0.25,
        gyro=(0.0, 0.0, 0.0),
        gyro_std=0.0,
        gyro_walk_std=0.0,
        accel_walk_std=0.0,
    )
    assert post.observe_velocity((4.0, 0.0, 0.0), std=0.1).modes[0].probability > 0.99


def test_root_ill_conditioned_and_invalid_inputs() -> None:
    factor = np.diag(np.geomspace(1e6, 1e-10, 15))
    factor[3, 0] = 1e6
    prior = RootState(point=_nav(), factor=factor)
    for _ in range(10):
        prior = filtering.observe_position(prior, (1.0, 2.0, 3.0), std=1e-7)
    assert_allclose(prior.factor[0, 0], 1e-7 / sqrt(10), rtol=1e-12)
    assert prior.factor[-1, -1] == 1e-10
    with pytest.raises(ValueError, match="triangular"):
        RootState(point=_nav(), factor=factor.T)
    with pytest.raises(ValueError, match="chart"):
        _step(RootState(point=_nav(), factor=np.eye(15)), motion.FreeChain(), "ckf")


@pytest.mark.parametrize("algorithm", get_args(Algorithm.__value__))
def test_specific_force_conditioned_projection_and_held_noise(
    algorithm: Algorithm,
) -> None:
    model = eskf.SpecificForce(
        accel=(1.0, 0.0, 9.81), gravity=(0.0, 0.0, -9.81), accel_std=0.2
    )
    body = filtering.project(_nav(), model=model, frame="body", algorithm=algorithm)
    assert_allclose(body.acceleration, [1.0, 0.0, 0.0], atol=1e-12)
    state = _step(RootState.from_state(_nav()), model, algorithm).full()
    assert_allclose(state.velocity, [4.0, 0.25, 0.0], atol=1e-12)
    assert_allclose(
        state.covariance[:3, 3:6], 0.5 * 0.25**3 * 0.2**2 * np.eye(3), atol=1e-13
    )


@pytest.mark.parametrize("algorithm", get_args(Algorithm.__value__))
@pytest.mark.parametrize("method", ["sola", "closed_form", "van_loan"])
def test_attitude_factor_equivalence(
    algorithm: Algorithm, method: mekf.Propagation
) -> None:
    initial = mekf.State(
        attitude=_nav().attitude,
        bias=(0.01, 0.02, 0.03),
        covariance=np.diag([0.02, 0.01, 0.03, 1e-4, 2e-4, 3e-4]),
    )

    def cycle[T: (mekf.State, mekf.RootState)](state: T) -> T:
        prediction = mekf.predict(
            state,
            (0.5, -0.3, 0.1),
            dt=0.1,
            gyro_std=0.01,
            bias_walk_std=0.003,
            algorithm=algorithm,
            method=method,
        )
        post = mekf.observe_vector(
            prediction,
            world=(1.0, 0.0, 0.0),
            body=(0.1, -1.0, 0.03),
            std=0.04,
            algorithm=algorithm,
        )
        return mekf.observe_attitude(
            post, initial.attitude, std=0.03, algorithm=algorithm
        )

    full = cycle(initial)
    factored = cycle(mekf.RootState.from_state(initial)).full()
    assert_allclose(full.attitude, factored.attitude, atol=1e-12)
    assert_allclose(full.bias, factored.bias, atol=1e-12)
    assert_allclose(full.covariance, factored.covariance, atol=1e-12)


@pytest.mark.parametrize("algorithm,radius", [("ckf", sqrt(6)), ("ukf", sqrt(7))])
def test_vector_update_respects_nonlinear_yaw_moments(
    algorithm: Algorithm, radius: float
) -> None:
    state = mekf.State(
        attitude=(1.0, 0.0, 0.0, 0.0),
        bias=(0.0, 0.0, 0.0),
        covariance=np.diag([0.0, 0.0, 0.04, 0.0, 0.0, 0.0]),
    )
    # Only the yaw pair has a nonzero y component in body axes.
    post = mekf.observe_vector(
        state,
        world=(1.0, 0.0, 0.0),
        body=(1.0, -0.05, 0.0),
        std=0.1,
        algorithm=algorithm,
    )
    y = np.sin(0.2 * radius) / radius
    expected = 0.2 * y * 0.05 / (y * y + 0.01)
    assert_allclose(
        hamilton.boxminus(post.attitude, state.attitude, frame="body"),
        [0.0, 0.0, expected],
        atol=1e-13,
    )


@pytest.mark.parametrize(
    "model",
    [
        Aerodynamics.csac(coefficient=0.01, density=1.0),
        Aerodynamics.cvac(
            frame="cartesian", coefficient=(-0.01, 0.02, 0.03), density=1.0
        ),
        Aerodynamics.cvac(frame="vtc", coefficient=(-0.01, 0.02, 0.03), density=1.0),
    ],
)
def test_batch_matches_individual_rk4_including_zero_flow(model: Aerodynamics) -> None:
    air = replace(model, wind=(1.0, 2.0, 3.0), external_acceleration=(1.0, 0.0, 0.0))
    n = 1 if model.representation == "scalar" else 3
    nav = air.initialize(_nav().with_residual_acceleration(std=0.2), prior=np.eye(n))
    samples = [
        replace(nav, velocity=air.wind),
        nav,
        nav.plus(np.linspace(-0.01, 0.01, nav.dimension)),
    ]
    batch = air.propagate_many(samples, 0.4)
    for point, out in zip(samples, batch, strict=True):
        ref = air(point, 0.4)
        assert_allclose(out.position, ref.position, atol=1e-14)
        assert_allclose(out.velocity, ref.velocity, atol=1e-14)
        assert out.parameters == ref.parameters


def test_factored_attitude_reset_with_parameter_cross_covariance() -> None:
    rng = np.random.default_rng(9)
    x = rng.normal(size=(16, 16)) * 0.02
    nav = replace(_nav(), parameters={"drag": 0.01}, covariance=x @ x.T)
    track = RootState.from_state(nav)
    measurement = hamilton.boxplus(nav.attitude, (0.08, -0.1, 0.12), frame="body")
    opposite = hamilton.negate(measurement)
    assert (
        filtering.observe_attitude(track, measurement, std=0.02, max_nis=0.0) is track
    )
    expected = eskf.observe_attitude(nav, measurement, std=0.02)
    result = filtering.observe_attitude(track, opposite, std=0.02).full()
    assert_allclose(result.covariance, expected.covariance, atol=1e-14)
    assert_allclose(
        result.coordinates(expected.attitude),
        expected.coordinates(expected.attitude),
        atol=1e-14,
    )
