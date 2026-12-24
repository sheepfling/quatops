"""External force implementations, variational flow and orbit invariants."""

from dataclasses import replace
from math import log, pi, sqrt

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import solve_ivp
from scipy.spatial.transform import Rotation

from quatops_estimation import eskf, filtering
from quatops_estimation.aerodynamics import Aerodynamics, ExponentialAtmosphere
from quatops_estimation.forces import (
    BodyThrust,
    CentralGravity,
    Force,
    ForceEvaluation,
    TranslationalDynamics,
    UniformGravity,
)
from quatops_estimation.imm import Bank, Mode
from quatops_estimation.inference import Rule

_MU = 3.986004418e14
_R = 6378137.0
_A = 7e6
_J2 = 1.082629821313e-3
_INITIAL = eskf.State(
    position=(_A, 0.0, 0.0),
    velocity=(0.0, sqrt(_MU / _A), 0.0),
    attitude=(1.0, 0.0, 0.0, 0.0),
    accel_bias=(0.0, 0.0, 0.0),
    gyro_bias=(0.0, 0.0, 0.0),
    covariance=np.diag([100.0] * 3 + [0.01] * 3 + [1e-8] * 9),
)
_GRAVITY = CentralGravity(mu=_MU, radius=_R)
_ORBIT = TranslationalDynamics(forces=[_GRAVITY])


def test_full_period_and_invariants() -> None:
    point: eskf.Nominal = _INITIAL
    dt = 2 * pi * sqrt(_A**3 / _MU) / 600
    peak = 0.0
    for _ in range(600):
        step = _ORBIT(point, dt)
        point = eskf.advance(point, step, point.attitude)
        energy = np.dot(point.velocity, point.velocity) / 2 - _MU / np.linalg.norm(
            point.position
        )
        peak = max(peak, abs(energy / (-_MU / (2 * _A)) - 1))
    assert peak < 1e-9
    assert_allclose(point.position, _INITIAL.position, atol=0.05, rtol=0)
    assert_allclose(point.velocity, _INITIAL.velocity, atol=5e-5, rtol=0)
    assert_allclose(
        np.cross(point.position, point.velocity),
        np.cross(_INITIAL.position, _INITIAL.velocity),
        rtol=1e-9,
    )


@pytest.mark.parametrize("j2", [0.0, _J2])
def test_gravity_from_independent_potential(j2: float) -> None:
    field = replace(_GRAVITY, j2=j2)

    def potential(x: np.ndarray) -> float:
        r = np.linalg.norm(x)
        return float(
            -_MU / r * (1 - j2 * (_R / r) ** 2 * (3 * (x[2] / r) ** 2 - 1) / 2)
        )

    for x in (
        np.array([_A, 0.0, 0.0]),
        np.array([0.0, 0.0, _A]),
        np.array([4e6, -5e6, 3e6]),
    ):

        def acceleration(p: np.ndarray) -> np.ndarray:
            return field.evaluate(
                replace(_INITIAL, position=tuple(p)), 0.0
            ).acceleration

        term = field.evaluate(replace(_INITIAL, position=tuple(x)), 0.0)
        numerical = np.array(
            [(potential(x - d) - potential(x + d)) / 2 for d in np.eye(3)]
        )
        assert_allclose(term.acceleration, numerical, atol=2e-8, rtol=0)
        gradient = np.column_stack(
            [(acceleration(x + d) - acceleration(x - d)) / 2 for d in np.eye(3)]
        )
        assert_allclose(term.jacobian[:, :3], gradient, atol=4e-15, rtol=0)
        assert_allclose(gradient, gradient.T, atol=5e-15)
        assert abs(np.trace(gradient)) < 5e-15


def test_eccentric_orbit_covariance_against_numerical_flow() -> None:
    state = replace(_INITIAL, velocity=(100.0, 7700.0, 1200.0))
    initial = np.array([*state.position, *state.velocity])

    def flow(x: np.ndarray) -> np.ndarray:
        def rhs(t: float, y: np.ndarray) -> np.ndarray:
            return np.concatenate([y[3:], -_MU * y[:3] / np.linalg.norm(y[:3]) ** 3])

        return solve_ivp(
            rhs, (0.0, 10.0), x, method="DOP853", rtol=1e-12, atol=1e-12
        ).y[:, -1]

    scales = np.array([10.0] * 3 + [0.1] * 3)
    phi = np.column_stack(
        [
            (flow(initial + d) - flow(initial - d)) / (2 * h)
            for d, h in zip(np.diag(scales), scales, strict=True)
        ]
    )
    step = _ORBIT(state, 10.0)
    assert_allclose([*step.position, *step.velocity], flow(initial), atol=2e-5, rtol=0)
    assert_allclose(step.jacobian[:, :6], phi, atol=1e-8)
    result = filtering.predict(
        state,
        model=_ORBIT,
        dt=10.0,
        gyro=(0, 0, 0),
        gyro_std=0.0,
        gyro_walk_std=0.0,
        accel_walk_std=0.0,
    )
    assert_allclose(
        result.covariance[:6, :6], phi @ state.covariance[:6, :6] @ phi.T, atol=5e-8
    )


def test_thrust_mass_and_angle_derivative() -> None:
    q = Rotation.from_euler("z", 90, degrees=True)
    state = replace(
        _INITIAL,
        position=(0.0, 0.0, 0.0),
        velocity=(0.0, 0.0, 0.0),
        attitude=tuple(np.roll(q.as_quat(), 1)),
    )
    thrust = BodyThrust(thrust=(500.0, 0.0, 0.0), mass=100.0, mass_flow=1.0)
    model = TranslationalDynamics(
        forces=[thrust, UniformGravity(gravity=(0.0, 0.0, -9.0))]
    )
    step = model(state, 1.0)
    dv = 500 * log(100 / 99)
    assert_allclose(step.velocity, [0.0, dv, -9.0], atol=1e-9, rtol=0)
    assert_allclose(
        step.jacobian[3:6, 6:9],
        np.column_stack([q.apply(np.cross(d, [dv, 0.0, 0.0])) for d in np.eye(3)]),
        atol=1e-9,
    )
    with pytest.raises(ValueError, match="mass"):
        model(state, 100.0)


@pytest.mark.parametrize(
    "air",
    [
        Aerodynamics.csac(coefficient=0.002, density=1.0),
        Aerodynamics.cvac(frame="vtc", coefficient=(-0.002, 0.0008, 0.0), density=1.0),
    ],
)
def test_aerodynamic_composition(air: Aerodynamics) -> None:
    state = air.initialize(
        replace(_INITIAL, velocity=(40.0, 20.0, 3.0)).with_residual_acceleration(
            std=0.1, mean=(0.1, 0.2, 0.3)
        ),
        prior=np.eye(len(np.atleast_1d(air.coefficient))) * 1e-8,
    )
    gravity = UniformGravity(gravity=(0.0, 0.0, -9.8))
    model = TranslationalDynamics(forces=[gravity, air])
    expected = replace(air, external_acceleration=gravity.gravity)(state, 0.1)
    actual = model(state, 0.1)
    assert_allclose(actual.velocity, expected.velocity)
    assert_allclose(actual.jacobian, expected.jacobian, atol=1e-12)
    assert actual.parameters == state.parameters


@pytest.mark.parametrize("algorithm", ["ekf", "ckf", "ukf", "hybrid"])
def test_filter_paths(algorithm: Rule) -> None:
    root = filtering.RootState.from_state(_INITIAL)
    result = filtering.predict(
        root,
        model=_ORBIT,
        gyro=(0, 0, 0),
        dt=1.0,
        gyro_std=0.0,
        gyro_walk_std=0.0,
        accel_walk_std=0.0,
        algorithm=algorithm,
    )
    assert_allclose(
        result.point.position, _ORBIT(_INITIAL, 1.0).position, atol=1e-6, rtol=0
    )
    np.linalg.cholesky(result.full().covariance)
    assert _ORBIT.prediction_partition(_INITIAL).nonlinear == tuple(range(6))
    for frame in ("world", "body"):
        projected = filtering.project(
            root, model=_ORBIT, algorithm=algorithm, frame=frame
        )
        assert_allclose(projected.acceleration, [-_MU / _A**2, 0.0, 0.0], atol=1e-6)


class _Spring(Force):
    def evaluate(self, state: eskf.Nominal, elapsed: float) -> ForceEvaluation:
        return ForceEvaluation(
            acceleration=-np.array(state.position), jacobian=-np.eye(3, state.dimension)
        )


def test_custom_force_and_domain_errors() -> None:
    spring = TranslationalDynamics(forces=[_Spring()])
    assert spring.prediction_partition(_INITIAL).nonlinear == tuple(range(15))
    assert_allclose(spring(_INITIAL, 0.01).velocity[0], -_A * np.sin(0.01), rtol=1e-9)
    with pytest.raises(ValueError):
        CentralGravity(mu=-1.0)
    with pytest.raises(ValueError):
        CentralGravity(mu=_MU, j2=_J2)
    with pytest.raises(ValueError, match="exterior"):
        _ORBIT(replace(_INITIAL, position=(1.0, 0.0, 0.0)), 1.0)
    with pytest.raises(ValueError):
        _ORBIT(_INITIAL, 0.0)


def test_rotating_air_density_and_coupled_transition() -> None:
    air = Aerodynamics.cvac(
        frame="vtc", coefficient=(-0.002, 0.001, 0.0008), density=1.2
    )
    shell = ExponentialAtmosphere(
        air=air, radius=_R, scale_height=8000.0, angular_velocity=(0.0, 0.0, 7e-5)
    )
    state = replace(
        _INITIAL, position=(_R + 8000.0, 0.0, 0.0), velocity=(30.0, 490.0, 12.0)
    )
    relative = np.asarray(state.velocity) - np.cross(
        shell.angular_velocity, state.position
    )
    assert_allclose(
        shell.evaluate(state, 0.0).acceleration, air.load(relative).acceleration / np.e
    )
    state = air.initialize(state, prior=1e-8 * np.eye(3))
    model = TranslationalDynamics(
        forces=[
            replace(_GRAVITY, j2=_J2),
            shell,
            BodyThrust(thrust=(1500.0, 300.0, 0.0), mass=100.0, mass_flow=0.3),
        ]
    )
    dt = 0.5

    def velocity(point: eskf.Nominal) -> np.ndarray:
        return np.asarray(model(point, dt).velocity)

    scales = np.array([0.5] * 3 + [1e-3] * 3 + [1e-5] * 9 + [1e-7] * 3)
    numeric = np.column_stack(
        [
            (velocity(state.plus(d)) - velocity(state.plus(-d))) / (2 * h)
            for d, h in zip(np.diag(scales), scales, strict=True)
        ]
    )
    assert_allclose(model(state, dt).jacobian[3:6], numeric, atol=1e-6, rtol=1e-6)
    with pytest.raises(ValueError, match="exterior"):
        shell.evaluate(replace(state, position=(_R - 1, 0.0, 0.0)), 0.0)
    with pytest.raises(ValueError, match="scale height"):
        replace(shell, scale_height=0.0)


def test_substeps_preserve_elapsed_time_and_linearization() -> None:
    thrust = BodyThrust(thrust=(80.0, 0.0, 0.0), mass=10.0, mass_flow=1.0)
    model = TranslationalDynamics(forces=[thrust], substeps=16)
    step = model(_INITIAL, 2.0)
    dv = 80 * log(10 / 8)
    assert step.velocity[0] == pytest.approx(dv, abs=1e-8)
    assert step.jacobian[4, 8] == pytest.approx(dv, abs=1e-8)
    assert_allclose(step.jacobian[:3, 3:6], 2 * np.eye(3))
    with pytest.raises(ValueError, match="substeps"):
        replace(model, substeps=0)


def test_imm_powered_to_free_fall() -> None:
    gravity = UniformGravity(gravity=(0.0, 0.0, -9.0))
    powered = TranslationalDynamics(
        forces=[gravity, BodyThrust(mass=10.0, thrust=(0.0, 0.0, 120.0))]
    )
    unpowered = TranslationalDynamics(forces=[gravity])
    initial = replace(_INITIAL, position=(0.0, 0.0, 0.0), velocity=(0.0, 0.0, 0.0))
    bank = Bank(
        modes=(
            Mode(
                name="powered",
                model=powered,
                state=initial,
                algorithm="hybrid",
                probability=0.5,
            ),
            Mode(
                name="coast",
                model=unpowered,
                state=initial,
                algorithm="hybrid",
                probability=0.5,
            ),
        )
    )
    # Closed form for a one-second burn followed by one second of free fall.
    for k in range(1, 21):
        t = k * 0.1
        bank = bank.predict(
            transition=[[0.95, 0.05], [0.05, 0.95]],
            gyro=(0.0, 0.0, 0.0),
            dt=0.1,
            gyro_std=0.0,
            gyro_walk_std=0.0,
            accel_walk_std=0.0,
        )
        bank = bank.observe_velocity((0.0, 0.0, 12 * min(t, 1.0) - 9 * t), std=0.1)
        if k == 10:
            assert bank.modes[0].probability > 0.99
    assert bank.modes[1].probability > 0.99
    assert_allclose(bank.estimate().velocity, [0.0, 0.0, -6.0], atol=1e-5)
