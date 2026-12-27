"""Analytical IMM weights, attitude charts, and different-dimensional mixing."""

from dataclasses import replace
from functools import partial
from math import pi

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from quatops_estimation import eskf, motion
from quatops_estimation.aerodynamics import Aerodynamics
from quatops_estimation.imm import Bank, GyroControl, Mode
from quatops_estimation.inference import Update
from quatops_estimation.measurements import GpsPosition
from quatops_estimation.switching import TransitionModel, TransitionReport


def _mode(name: str, x: float, probability: float, yaw: float = 0.0) -> Mode:
    z = Rotation.from_rotvec([0, 0, yaw]).as_quat()
    state = eskf.State(
        position=(x, 0, 0),
        velocity=(0, 0, 0),
        attitude=(z[3], 0, 0, z[2]),
        accel_bias=(0, 0, 0),
        gyro_bias=(0, 0, 0),
        covariance=np.zeros((15, 15)),
    )
    return Mode(
        name=name, model=motion.free_chain, state=state, probability=probability
    )


def _step(bank: Bank, transition: np.ndarray) -> Bank:
    return bank.predict(
        transition=transition,
        gyro=(0, 0, 0),
        dt=0.1,
        gyro_std=0,
        gyro_walk_std=0,
        accel_walk_std=0,
    )


def test_asymmetric_markov_mixing_and_spread() -> None:
    bank = Bank(modes=(_mode("a", 0.0, 0.75), _mode("b", 4.0, 0.25)))
    result = _step(bank, np.array([[0.8, 0.2], [0.4, 0.6]]))
    a, b = result.modes
    assert_allclose([a.probability, b.probability], [0.7, 0.3])
    assert_allclose(a.state.position[0], 4 / 7)
    assert_allclose(b.state.position[0], 2)
    fused = result.estimate()
    assert_allclose(fused.position, [1, 0, 0])
    assert_allclose(fused.covariance[0, 0], 3)
    assert_allclose(bank.estimate().covariance, fused.covariance)


def test_gaussian_determinant_and_extreme_innovation() -> None:
    a = _mode("a", 0.0, 0.5)
    b = _mode("b", 0.0, 0.5)
    b = replace(b, state=replace(b.state, covariance=3 * np.eye(15)))
    bank = Bank(modes=(a, b))
    assert_allclose(
        bank.observe_position([0.0, 0.0, 0.0], std=1.0).modes[0].probability, 8 / 9
    )
    result = bank.observe_velocity([100.0, 0.0, 0.0], std=1.0)
    assert result.modes[1].probability == 1
    assert_allclose(result.modes[1].state.velocity, [75.0, 0.0, 0.0])
    revived = _step(result, np.array([[0.9, 0.1], [0.2, 0.8]]))
    assert_allclose(revived.modes[0].probability, 0.2)


def test_attitude_mixing_around_pi_and_cross_covariance() -> None:
    a = _mode("a", -1, 0.5, pi - 0.1)
    b = _mode("b", 1, 0.5, -pi + 0.1)
    estimate = Bank(modes=(a, b)).estimate()
    assert_allclose(abs(estimate.attitude[3]), 1.0)
    assert_allclose(estimate.covariance[0, 8], 0.1)
    assert_allclose(estimate.covariance[8, 8], 0.01)
    flipped = replace(
        b, state=replace(b.state, attitude=tuple(-np.array(b.state.attitude)))
    )
    assert_allclose(
        Bank(modes=(a, flipped)).estimate().covariance, estimate.covariance, atol=1e-14
    )


def test_different_dimension_interaction_retains_self_and_resets_on_entry() -> None:
    nav = _mode("a", 0, 1).state
    scalar = Aerodynamics.csac(coefficient=0.01, density=1.0)
    vector = Aerodynamics.cvac(frame="vtc", coefficient=(-0.01, 0.0, 0.0), density=1.0)
    enter_scalar = partial(scalar.initialize, prior=np.array([[0.01]]))
    enter_vector = partial(vector.initialize, prior=0.02 * np.eye(3))
    a = Mode(
        name="csac",
        model=scalar,
        state=replace(enter_scalar(nav), parameters={"drag": 0.03}),
        enter=enter_scalar,
        probability=0.5,
    )
    b = Mode(
        name="cvac",
        model=vector,
        state=enter_vector(nav),
        enter=enter_vector,
        probability=0.5,
    )
    bank = Bank(modes=(a, b))
    result = _step(bank, np.full((2, 2), 0.5))
    assert_allclose(result.modes[0].state.parameters["drag"], 0.02)
    assert_allclose(result.modes[0].state.covariance[-1, -1], 0.0101)
    assert result.modes[1].state.parameters == b.state.parameters
    assert result.estimate().covariance.shape == (15, 15)
    assert _step(bank, np.eye(2)).modes[0].state.parameters == a.state.parameters
    with pytest.raises(ValueError, match="layout"):
        _step(Bank(modes=(replace(a, enter=enter_vector), b)), np.full((2, 2), 0.5))


def test_invalid_inputs() -> None:
    a = _mode("a", 0, 0.5)
    b = _mode("b", 1, 0.5, pi)
    with pytest.raises(ValueError, match="unique"):
        Bank(modes=(a, a))
    with pytest.raises(ValueError, match="sum"):
        Bank(modes=(b,))
    bank = Bank(modes=(a, b))
    with pytest.raises(ValueError, match="ambiguous"):
        bank.estimate()
    for matrix in (np.eye(3), np.ones((2, 2)), np.array([[-0.1, 1.1], [0.0, 1.0]])):
        with pytest.raises(ValueError, match="transition"):
            _step(bank, matrix)


def test_covariance_transport_against_local_rotation_differences() -> None:
    a = _mode("a", 0.0, 0.5, -0.4)
    b = _mode("b", 0.0, 0.5, 0.4)
    perturb = np.zeros(15)
    perturb[[0, 6]] = [0.2, 0.1]
    a = replace(a, state=replace(a.state, covariance=np.outer(perturb, perturb)))
    estimate = Bank(modes=(a, b)).estimate()
    center = Rotation.from_rotvec([0.0, 0.0, -0.4])
    eps = 1e-5
    plus = (center * Rotation.from_rotvec(eps * perturb[6:9])).as_rotvec()
    minus = (center * Rotation.from_rotvec(-eps * perturb[6:9])).as_rotvec()
    perturb[6:9] = (plus - minus) / (2 * eps)
    expected = 0.5 * np.outer(perturb, perturb)
    expected[8, 8] += 0.4**2
    assert_allclose(estimate.covariance, expected, atol=1e-11)


def test_independent_process_noise_per_mode() -> None:
    a = replace(_mode("a", 0.0, 0.25), process_noise=lambda dt: np.eye(3) * dt)
    b = _mode("b", 0.0, 0.75)
    result = _step(Bank(modes=(a, b)), np.eye(2))
    assert_allclose(result.estimate().covariance[:3, :3], 0.025 * np.eye(3))


def test_diagnostics_include_rejections_and_skip_dormant_modes() -> None:
    bank = Bank(modes=(_mode("a", 0, 0.75), _mode("b", 5, 0.25), _mode("c", 9, 0)))
    sensor = GpsPosition(position=(0.0, 0.0, 0.0), covariance=np.eye(3))
    events: list[Update[Mode]] = []
    result = bank.update(sensor, max_nis=4, on_mode=events.append)
    assert [r.state.name for r in events] == ["a", "b"]
    assert [r.accepted for r in events] == [True, False]
    assert_allclose([r.nis for r in events], [0.0, 25.0])
    assert_allclose([r.state.probability for r in events], [0.75, 0.25])
    assert_allclose([m.probability for m in result.modes], [1, 0, 0])


def test_explicit_state_group_retains_joint_moments_only_within_group() -> None:
    nav = _mode("a", 0, 1).state
    scalar = Aerodynamics.csac(coefficient=0.01, density=1.0)
    enter = partial(scalar.initialize, prior=np.array([[0.01]]))
    prior = enter(nav)
    covariance = prior.covariance.copy()
    covariance[0, 0] = 1
    covariance[-1, 0] = covariance[0, -1] = 0.05
    learned = replace(prior, parameters={"drag": 0.03}, covariance=covariance)
    a = Mode(
        name="slow",
        state_group="capsule",
        model=scalar,
        state=learned,
        enter=enter,
        probability=0.5,
    )
    b = replace(a, name="fast", state=prior)
    mix = np.full((2, 2), 0.5)
    prior_bank = Bank(modes=(a, b))
    summary = prior_bank.parameter("drag", state_group="capsule")
    assert summary.mean == pytest.approx(0.02)
    assert summary.variance == pytest.approx(0.0101)
    assert summary.probability == 1.0
    with pytest.raises(ValueError):
        prior_bank.parameter("mass", state_group="capsule")
    result = _step(prior_bank, mix)
    for mode in result.modes:
        assert_allclose(mode.state.parameters["drag"], 0.02)
        assert_allclose(mode.state.covariance[-1, -1], 0.0101)
        assert_allclose(mode.state.covariance[0, -1], 0.025)
    for group in (None, "canopy"):
        reset = _step(Bank(modes=(a, replace(b, state_group=group))), mix).modes[1]
        assert_allclose(reset.state.parameters["drag"], 0.01)
        assert_allclose(reset.state.covariance[0, -1], 0.0, atol=1e-14)
    with pytest.raises(ValueError, match="layout"):
        Bank(modes=(a, replace(b, state=replace(prior, parameters={"other": 0.01}))))
    with pytest.raises(ValueError, match="group"):
        replace(a, state_group=" ")


class _PositionPolicy(TransitionModel[Mode]):
    def matrix(
        self, modes: tuple[Mode, ...], *, dt: float, start: float | None = None
    ) -> np.ndarray:
        if modes[0].state.position[0] > 1:
            return np.array([[0.1, 0.9], [0.0, 1.0]])
        return np.eye(2)


def test_bundled_control_state_switching_and_diagnostics() -> None:
    a = _mode("a", 2.0, 1.0)
    b = _mode("b", 0.0, 0.0)
    bank = Bank(modes=(a, b), switching=_PositionPolicy())
    control = GyroControl(
        gyro=(0.0, 0.0, 0.0), gyro_std=0.0, gyro_walk_std=0.0, accel_walk_std=0.0
    )
    reports: list[TransitionReport] = []
    result = bank.advance(control, dt=0.5, on_transition=reports.append)
    assert result.dominant.name == "b"
    assert reports[0].names == ("a", "b")
    assert_allclose(reports[0].mass, [[0.1, 0.9], [0.0, 0.0]])
    assert not reports[0].mass.flags.writeable
    assert not reports[0].matrix.flags.writeable
    assert result.switching is bank.switching
    assert bank.advance(control, dt=0.5, transition=np.eye(2)).dominant.name == "a"
    with pytest.raises(ValueError, match="configure switching"):
        replace(bank, switching=None).advance(control, dt=0.5)


def test_observation_factory_uses_only_active_priors() -> None:
    bank = Bank(modes=(_mode("a", 0, 0.5), _mode("b", 0, 0.5), _mode("off", 0, 0)))
    calls: list[str] = []

    def sensor(mode: Mode) -> GpsPosition:
        calls.append(mode.name)
        variance = 1.0 if mode.name == "a" else 4.0
        return GpsPosition(position=(0, 0, 0), covariance=variance * np.eye(3))

    posterior = bank.update(sensor)
    assert calls == ["a", "b"]
    assert_allclose([m.probability for m in posterior.modes], [8 / 9, 1 / 9, 0])


@pytest.mark.parametrize(
    "weights",
    [
        # Normalizing can round either the input or the recomputed column above 1.
        [1, 0],
        [0.7082358893315694, 0.2917641106684307],
        [0.5306997851101177, 0.16199860172669825, 0.30730161316318394],
    ],
)
def test_all_sources_switch_to_one_destination(weights: list[float]) -> None:
    bank = Bank(modes=tuple(_mode(str(i), float(i), w) for i, w in enumerate(weights)))
    transition = np.zeros((len(weights), len(weights)), dtype=int)
    transition[:, 0] = 1.0
    result = _step(bank, transition)
    assert result.dominant.probability == pytest.approx(1.0)
    assert all(m.probability == 0.0 for m in result.modes[1:])
    assert_allclose(
        result.estimate().position[0],
        np.average(np.arange(len(weights)), weights=weights),
    )
    # User probabilities remain subject to the strict public contract.
    with pytest.raises(ValueError, match="probability"):
        _mode("invalid", 0.0, np.nextafter(1.0, 2.0))


def test_roundoff_does_not_accumulate_during_an_observation_gap() -> None:
    bank = Bank(modes=(_mode("a", 1.0, 0.5), _mode("b", 1.0, 0.5)))
    # Each row is valid to the declared 1e-12 tolerance.
    transition = np.array([[0.8, 0.2], [0.2, 0.8]]) * (1.0 + 1e-13)
    for _ in range(25):
        bank = _step(bank, transition)
    assert_allclose([m.probability for m in bank.modes], [0.5, 0.5], atol=1e-15, rtol=0)
    with pytest.raises(ValueError, match="row-stochastic"):
        _step(bank, transition * 1.0001)


def test_model_controls_are_bound_only_after_mixing() -> None:
    a = _mode("a", 0.0, 0.75)
    b = _mode("b", 4.0, 0.25)
    bank = Bank(modes=(a, b))
    calls: list[str] = []

    def current(mode: Mode) -> eskf.MotionModel:
        calls.append(mode.name)
        assert mode.state.position[0] == pytest.approx(1.0)
        assert mode.probability == pytest.approx(1.0)
        return eskf.SpecificForce(
            accel=(mode.state.position[0], 0.0, 0.0),
            gravity=(0.0, 0.0, 0.0),
            accel_std=0.1,
        )

    control = GyroControl(
        gyro=(0.0, 0.0, 0.0), gyro_std=0.0, gyro_walk_std=0.0, accel_walk_std=0.0
    )
    result = bank.advance(
        control, dt=2.0, transition=[[0, 1], [0, 1]], model_for=current
    )
    assert calls == ["b"]
    assert result.modes[0].model is a.model
    assert isinstance(result.modes[1].model, eskf.SpecificForce)
    assert_allclose(result.estimate().position, [3.0, 0.0, 0.0])
    assert_allclose(result.estimate().velocity, [2.0, 0.0, 0.0])
