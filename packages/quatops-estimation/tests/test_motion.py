"""Vehicle trajectories, numerical linearizations and custom motion models."""

from dataclasses import replace
from math import atan, pi

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import solve_ivp
from scipy.spatial.transform import Rotation

from quatops_estimation import eskf
from quatops_estimation.aerodynamics import Aerodynamics, Representation
from quatops_estimation.motion import (
    ConstantJerk,
    KinematicBicycle,
    QuadraticDrag,
    free_chain,
)
from quatops_estimation.process_noise import ProcessNoise, WhiteNoise


def _start() -> eskf.State:
    return eskf.State(
        position=(1.0, 2.0, 3.0),
        velocity=(7.0, -2.0, 1.0),
        attitude=(1.0, 0.0, 0.0, 0.0),
        accel_bias=(0.0, 0.0, 0.0),
        gyro_bias=(0.0, 0.0, 0.0),
        covariance=np.zeros((15, 15)),
    )


def _advance(
    state: eskf.State,
    model: eskf.TranslationModel,
    dt: float,
    noise: ProcessNoise | None = None,
) -> eskf.State:
    return eskf.predict_motion(
        state,
        model=model,
        gyro=(0.5, -0.2, 0.3),
        dt=dt,
        gyro_std=0.0,
        gyro_walk_std=0.0,
        accel_walk_std=0.0,
        process_noise=noise,
    )


def test_wind_relative_drag_against_independent_ode() -> None:
    state = _start()
    wind = np.array([-3.0, 1.0, 0.5])
    drag = QuadraticDrag(coefficient=0.2, wind=(-3.0, 1.0, 0.5))

    def rhs(t: float, y: np.ndarray) -> np.ndarray:
        air = y[3:] - wind
        return np.concatenate([y[3:], -0.2 * np.linalg.norm(air) * air])

    ref = solve_ivp(
        rhs,
        (0.0, 2.0),
        np.concatenate([state.position, state.velocity]),
        rtol=1e-12,
        atol=1e-13,
    )
    assert ref.success
    actual = _advance(state, drag, 2.0)
    assert_allclose([*actual.position, *actual.velocity], ref.y[:, -1], atol=1e-11)
    split = _advance(_advance(state, drag, 0.4), drag, 1.6)
    assert_allclose(split.position, actual.position, atol=1e-13)
    assert_allclose(split.velocity, actual.velocity, atol=1e-13)


def test_ballistic_and_zero_airspeed_limits() -> None:
    state = _start()
    ballistic = QuadraticDrag(coefficient=0.0, external_acceleration=(0, 0, -9.81))
    post = _advance(state, ballistic, 2.0)
    assert_allclose(post.position, [15.0, -2.0, 5.0 - 19.62])
    assert_allclose(post.velocity, [7.0, -2.0, 1.0 - 19.62])
    coast = QuadraticDrag(coefficient=0.4, wind=state.velocity)(state, 2.0)
    assert_allclose(coast.velocity, state.velocity)
    assert_allclose(coast.jacobian[:3, 3:6], 2 * np.eye(3))


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_rear_axle_quarter_circle_and_independent_gyro(sign: float) -> None:
    # A 4 m radius, signed 2 m/s speed, wheelbase 2 m.
    model = KinematicBicycle(wheelbase=2.0, speed=sign * 2, steering=atan(0.5))
    state = _start()
    turn = eskf.predict_motion(
        state,
        model=model,
        dt=pi,
        gyro=(0, 0, 0),
        gyro_std=0.0,
        gyro_walk_std=0.0,
        accel_walk_std=0.0,
    )
    assert_allclose(turn.position, [1 + sign * 4, 6, 3], atol=1e-13)
    assert_allclose(turn.velocity, [0, 2, 0], atol=1e-13)
    assert turn.attitude == state.attitude
    straight = _advance(state, replace(model, steering=0.0), 1.0)
    assert_allclose(straight.position, [1 + sign * 2, 2, 3])


def _rotation(state: eskf.State) -> Rotation:
    w, x, y, z = state.attitude
    return Rotation.from_quat([x, y, z, w])


def _perturb(state: eskf.State, d: np.ndarray) -> eskf.State:
    x, y, z, w = (_rotation(state) * Rotation.from_rotvec(d[6:9])).as_quat()
    assert state.residual_acceleration is not None
    return replace(
        state,
        position=state.position + d[:3],
        velocity=state.velocity + d[3:6],
        attitude=(w, x, y, z),
        accel_bias=state.accel_bias + d[9:12],
        gyro_bias=state.gyro_bias + d[12:15],
        residual_acceleration=state.residual_acceleration + d[15:],
    )


@pytest.mark.parametrize(
    "model",
    [
        QuadraticDrag(
            coefficient=0.17, wind=(0.3, 0.4, -0.6), external_acceleration=(0, 0, -9.81)
        ),
        KinematicBicycle(wheelbase=2.4, speed=7.0, steering=-0.3),
        free_chain,
        Aerodynamics(
            representation="vtc",
            coefficient=(-0.02, 0.01, 0.005),
            density=1.1,
            wind=(1.0, 2.0, 3.0),
        ),
    ],
)
def test_entire_transition_by_local_differences(model: eskf.TranslationModel) -> None:
    rng = np.random.default_rng(44)
    a = rng.normal(size=(18, 18))
    state = replace(
        _start(),
        attitude=(1.0, 0.12, 0.2, -0.3),
        covariance=a @ a.T,
        residual_acceleration=(0.1, 0.3, -0.4),
    )
    post = _advance(state, model, 0.3)

    def error(d: np.ndarray) -> np.ndarray:
        trial = _advance(_perturb(state, d), model, 0.3)
        return np.concatenate(
            [
                np.subtract(trial.position, post.position),
                np.subtract(trial.velocity, post.velocity),
                (_rotation(post).inv() * _rotation(trial)).as_rotvec(),
                d[9:],
            ]
        )

    eps = 1e-5
    phi = np.column_stack(
        [(error(d) - error(-d)) / (2 * eps) for d in eps * np.eye(18)]
    )
    assert_allclose(
        post.covariance, phi @ state.covariance @ phi.T, rtol=2e-8, atol=2e-8
    )


@pytest.mark.parametrize("steering", [0.0, 1e-10, -0.35])
def test_control_noise_and_independent_process_noise(steering: float) -> None:
    state = _start()
    car = KinematicBicycle(
        wheelbase=2.0, speed=10.0, steering=steering, speed_std=0.2, steering_std=0.04
    )

    def evaluate(speed: float, angle: float) -> np.ndarray:
        result = replace(car, speed=speed, steering=angle)(state, 0.6)
        return np.concatenate([result.position, result.velocity])

    h = 1e-5
    jac = np.column_stack(
        [
            (evaluate(10 + h, steering) - evaluate(10 - h, steering)) / (2 * h),
            (evaluate(10, steering + h) - evaluate(10, steering - h)) / (2 * h),
        ]
    )
    noise = WhiteNoise(driver="CWCA", spectral_density=0.05)
    post = _advance(state, car, 0.6, noise)
    expected = jac @ np.diag([0.2**2, 0.04**2]) @ jac.T + noise(0.6)
    assert_allclose(post.covariance[:6, :6], expected, atol=1e-9)
    assert_allclose(post.covariance[6:], 0.0)


def test_custom_model_and_bias_walk() -> None:
    def parked(state: eskf.State, dt: float) -> eskf.TranslationStep:
        j = np.zeros((6, 15))
        j[:3, :3] = np.eye(3)
        return eskf.TranslationStep(
            position=state.position,
            velocity=(0, 0, 0),
            jacobian=j,
            noise=np.eye(6) * dt,
        )

    state = _start()
    post = eskf.predict_motion(
        state,
        model=parked,
        dt=2.0,
        gyro=(0, 0, 0),
        gyro_std=0.1,
        gyro_walk_std=0.2,
        accel_walk_std=0.3,
    )
    assert post.position == state.position
    assert post.velocity == (0, 0, 0)
    assert_allclose(
        post.covariance, np.diag(np.repeat([2.0, 2.0, 0.04, 0.18, 0.08], 3))
    )
    with pytest.raises(ValueError, match="dimension"):
        _advance(state.with_residual_acceleration(std=0), parked, 1.0)


def test_invalid_vehicle_inputs() -> None:
    with pytest.raises(ValueError, match="coefficient"):
        QuadraticDrag(coefficient=-1.0)
    car = KinematicBicycle(wheelbase=2.0, speed=2.0, steering=0.0)
    with pytest.raises(ValueError, match="wheelbase"):
        replace(car, wheelbase=0.0)
    with pytest.raises(ValueError, match="steering"):
        replace(car, steering=pi / 2)
    with pytest.raises(ValueError, match="heading"):
        _advance(replace(_start(), attitude=(1.0, 0.0, 1.0, 0.0)), car, 1.0)
    with pytest.raises(ValueError, match="dt"):
        _advance(_start(), car, 0.0)
    with pytest.raises(ValueError, match="Jacobian"):
        eskf.TranslationStep(position=(0, 0, 0), velocity=(0, 0, 0), jacobian=np.eye(6))
    with pytest.raises(ValueError, match="semidefinite"):
        eskf.TranslationStep(
            position=(0, 0, 0),
            velocity=(0, 0, 0),
            jacobian=np.eye(6, 15),
            noise=-np.eye(6),
        )


def test_free_chain_propagates_acceleration_and_cross_covariance() -> None:
    state = _start()
    coast = _advance(state, free_chain, 2.0)
    assert_allclose(coast.position, [15.0, -2.0, 5.0])
    assert_allclose(coast.velocity, state.velocity)
    augmented = state.with_residual_acceleration(std=2.0, mean=(1.0, 0.0, -1.0))
    model = WhiteNoise(driver="CWCJ", spectral_density=1.0)
    step = _advance(augmented, free_chain, 2.0, model)
    assert_allclose(step.position, [17.0, -2.0, 3.0])
    assert_allclose(step.velocity, [9.0, -2.0, -1.0])
    assert_allclose(step.covariance[:3, 15:], (8.0 + 8.0 / 6) * np.eye(3))
    split = _advance(
        _advance(augmented, free_chain, 0.2, model), free_chain, 1.8, model
    )
    assert_allclose(split.covariance, step.covariance, atol=1e-13)


def test_air_model_converges_to_exact_drag() -> None:
    model = Aerodynamics(
        representation="scalar", density=1.2, coefficient=0.02, wind=(1.0, 0.0, 2.0)
    )
    exact = QuadraticDrag(coefficient=0.024, wind=model.wind)(_start(), 1.0)

    def error(count: int) -> float:
        step = _start()
        for _ in range(count):
            step = _advance(step, model, 1.0 / count)
        return float(
            np.max(
                np.abs(
                    np.subtract(
                        [step.position, step.velocity], [exact.position, exact.velocity]
                    )
                )
            )
        )

    fine = error(20)
    assert fine < 1e-8
    assert 14 < error(10) / fine < 18


@pytest.mark.parametrize("dt", [0.0, -0.1, np.nan, np.inf])
def test_direct_prediction_requires_positive_elapsed_time(dt: float) -> None:
    air = Aerodynamics(representation="scalar", coefficient=0.1, density=1.0)
    with pytest.raises(ValueError, match="dt"):
        air(_start(), dt)
    with pytest.raises(ValueError, match="dt"):
        free_chain(_start(), dt)


def test_joint_jerk_and_model_switch() -> None:
    model = ConstantJerk(snap_density=0.3)
    state = model.initialize(
        _start().with_residual_acceleration(std=0.5),
        mean=(3.0, 0.0, 0.0),
        prior=np.eye(3),
    )
    step = _advance(state, model, 2.0)
    assert_allclose(step.position, [19.0, -2.0, 5.0])
    assert_allclose(step.velocity, [13.0, -2.0, 1.0])
    assert step.residual_acceleration == (6.0, 0.0, 0.0)
    assert_allclose(step.covariance[0, 18], 8 / 6 + 0.3 * 16 / 24)
    assert_allclose(step.covariance[18, 18], 1.6)
    split = _advance(_advance(state, model, 0.7), model, 1.3)
    assert_allclose(split.covariance, step.covariance, atol=1e-13)
    assert_allclose(split.position, step.position)
    post = eskf.observe_velocity(step, (14.0, -2.0, 1.0), std=0.1)
    assert post.parameters["jerk_x"] > 3.0
    assert post.covariance[18, 18] < 1.6
    coast = post.without_parameters()
    assert coast.residual_acceleration == post.residual_acceleration
    assert_allclose(coast.covariance, post.covariance[:18, :18])
    nav = post.without_parameters(drop_acceleration=True)
    assert_allclose(nav.covariance, post.covariance[:15, :15])
    assert _advance(nav, free_chain, 0.2).velocity == post.velocity


def test_drag_is_learned_and_carried_between_predictions() -> None:
    air = Aerodynamics(representation="scalar", coefficient=0.01, density=1.0)
    state = air.initialize(_start(), prior=np.array([[1e-4]]))
    step = _advance(state, air, 0.2)
    assert step.covariance[3, 15] < 0.0
    rejected = eskf.observe_velocity(step, (5.0, -2.0, 1.0), std=0.01, max_nis=0.001)
    assert rejected is step
    post = eskf.observe_velocity(step, (6.84, -1.95, 0.97), std=0.01)
    assert post.parameters["drag"] > 0.01
    assert post.covariance[15, 15] < 1e-4
    expected = replace(air, coefficient=post.parameters["drag"])(
        post.without_parameters(), 0.2
    )
    assert_allclose(_advance(post, air, 0.2).velocity, expected.velocity)
    with pytest.raises(ValueError, match="parameters"):
        _advance(post, free_chain, 0.1)
    with pytest.raises(ValueError, match="parameters"):
        eskf.predict(
            post,
            gyro=(0, 0, 0),
            accel=(0, 0, 0),
            gravity=(0, 0, 0),
            dt=0.1,
            accel_std=0,
            gyro_std=0,
            gyro_walk_std=0,
            accel_walk_std=0,
        )


@pytest.mark.parametrize("representation", ["vtc", "cartesian"])
def test_coefficient_sensitivities(representation: Representation) -> None:
    alpha = np.array([-0.02, 0.01, 0.005])
    air = Aerodynamics(
        representation=representation, coefficient=(-0.02, 0.01, 0.005), density=1.1
    )
    base = _start().with_residual_acceleration(std=0.2)
    state = air.initialize(base, prior=np.eye(3))
    step = _advance(state, air, 0.3)

    def predicted(a: np.ndarray) -> np.ndarray:
        result = replace(air, coefficient=(a[0], a[1], a[2]))(base, 0.3)
        return np.concatenate([result.position, result.velocity])

    eps = 1e-6
    ref = np.column_stack(
        [
            (predicted(alpha + d) - predicted(alpha - d)) / (2 * eps)
            for d in eps * np.eye(3)
        ]
    )
    assert_allclose(step.covariance[:6, -3:], ref, atol=1e-8)
    incompatible = replace(
        air, representation="cartesian" if representation == "vtc" else "vtc"
    )
    with pytest.raises(ValueError, match="parameters"):
        _advance(step, incompatible, 0.1)


def test_custom_parameter_transition_and_correlated_noise() -> None:
    means = {"speed": 2.0}
    state = _start().with_parameters(means, prior=np.array([[1.0]]))
    means["speed"] = 50.0

    def conveyor(state: eskf.State, dt: float) -> eskf.TranslationStep:
        speed = state.parameters["speed"]
        j = np.eye(7, 16)
        j[6, 6] = 0.0
        j[6, 15] = 0.5
        j[0, 15] = dt
        impulse = np.array([dt, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0])
        return eskf.TranslationStep(
            position=(state.position[0] + speed * dt, 2.0, 3.0),
            velocity=state.velocity,
            parameters={"speed": 0.5 * speed},
            jacobian=j,
            noise=np.outer(impulse, impulse),
        )

    step = _advance(state, conveyor, 2.0)
    assert step.position[0] == 5.0
    assert step.parameters["speed"] == 1.0
    assert_allclose(
        step.covariance[np.ix_([0, 15], [0, 15])], [[8.0, 3.0], [3.0, 1.25]]
    )
    post = eskf.observe_position(step, (8.0, 2.0, 3.0), std=1.0)
    assert_allclose(post.parameters["speed"], 2.0)
    assert_allclose(post.covariance[15, 15], 0.25)
