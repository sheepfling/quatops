"""Exercise vehicle-independent bank, switching, correction and reporting contracts."""

from collections.abc import Collection
from dataclasses import replace
from itertools import islice
from math import pi
from pathlib import Path

import numpy as np
import pytest

from qualification import friendship_imu as flight
from qualification import road_imm
from qualification.experiment import Experiment, Inputs, Observation, Sensors
from qualification.imm_replay import replay
from qualification.imm_scores import summarize
from qualification.inertial import Inertial
from qualification.road import Drive
from quatops_estimation import eskf
from quatops_estimation.eskf import SpecificForce
from quatops_estimation.imm import Bank, Mode
from quatops_estimation.motion import FreeChain
from quatops_estimation.navigation_config import (
    Coast,
    ModeConfig,
    NavigationConfig,
    NavigationSetup,
    SensorConfig,
)
from quatops_estimation.switching import (
    FixedTransition,
    ScheduledTransition,
    Stage,
    TransitionReport,
)


def _road(duration_s: float = 0.35) -> Experiment[str]:
    return Experiment(
        trajectory=Drive(duration_s=duration_s),
        sensors=Sensors(profile="ideal", hz=10, star_period_s=None, fix_period_s=None),
    )


def _setup() -> NavigationSetup:
    prior = road_imm.initial_state()
    straight = Mode(name="cartesian", model=FreeChain(), state=prior, probability=1.0)
    agile = ModeConfig(
        name="wheels/low grip",
        probability=0.0,
        motion=Coast(kind="coast"),
        driver="CWCJ",
        acceleration_std=0.5,
        spectral_density=0.01,
    ).initialize(prior)
    switching = FixedTransition(
        names=(agile.name, straight.name),
        probabilities=np.array([[0.75, 0.25], [0.1, 0.9]]),
    )
    return SensorConfig(gyro_density=0.001).initialize(
        Bank(modes=(straight, agile), switching=switching)
    )


def test_road_and_json_banks_share_one_measurement_realization() -> None:
    drive = Experiment(
        trajectory=Drive(duration_s=4.0),
        sensors=Sensors(hz=20, profile="ICM-42688-P", star_period_s=None),
    )
    observations = list(drive.observations(seed=41))
    prior = road_imm.initial_state()
    custom = road_imm.navigation(prior)
    path = (
        Path(__file__).resolve().parents[2]
        / "packages/quatops-estimation/examples/navigation.json"
    )
    config = NavigationConfig.model_validate_json(path.read_bytes())
    native = list(replay(observations, setup=custom))
    portable = list(replay(observations, setup=config.initialize(prior)))
    for reading, first, second in zip(observations, native, portable, strict=True):
        assert first.inputs is second.inputs is reading.inputs
        assert first.reference is second.reference is reading.reference
        np.linalg.cholesky(first.estimate.state.covariance)
        np.linalg.cholesky(second.estimate.state.covariance)
    summary = summarize(native)[0]
    assert summary.phase == "drive"
    assert summary.fixes == 4 and summary.stars == 0
    assert summary.mean_star_nis is None and summary.pv_dimension == 6
    assert [m.name for m in summary.mean_probabilities] == ["free", "rolling"]
    assert [m.name for m in summarize(portable)[0].mean_probabilities] == [
        "coast",
        "braking",
    ]
    assert [m.probability for m in custom.bank.modes] == [0.5, 0.5]


def test_gates_preserve_the_configured_law_and_reactivate_augmented_modes() -> None:
    setup = _setup()
    transitions: list[TransitionReport] = []

    def eligible(bank: Bank, inputs: Inputs) -> set[str] | None:
        assert not hasattr(inputs, "phase")
        if inputs.seconds <= 0.1:
            return {bank.modes[1].name}
        if inputs.seconds <= 0.2:
            return {bank.modes[0].name}
        return None

    rows = list(
        replay(
            _road().observations(seed=3),
            setup=setup,
            eligible=eligible,
            on_transition=transitions.append,
        )
    )
    assert [r.estimate.bank.dominant.name for r in rows[:2]] == [
        "wheels/low grip",
        "cartesian",
    ]
    assert rows[2].estimate.bank.modes[1].state.dimension == 18
    assert rows[2].estimate.state.dimension == 15
    np.testing.assert_allclose(transitions[0].mass, [[0, 1], [0, 0]])
    np.testing.assert_allclose(transitions[1].mass, [[0, 0], [1, 0]])
    np.testing.assert_allclose(transitions[2].matrix, [[0.9, 0.1], [0.25, 0.75]])
    assert all(row.estimate.bank.switching is setup.bank.switching for row in rows)

    # A final half interval contributes only half the weight of a full one.
    report = summarize(rows)[0]
    assert report.seconds == pytest.approx(0.35)
    assert report.mean_probabilities[1].probability == pytest.approx(
        (1 + 0 + 0.1 + 0.5 * (0.9 * 0.1 + 0.1 * 0.75)) / 3.5
    )
    assert report.fixes == report.stars == 0
    assert report.mean_pv_nis is report.pv_dimension is None


@pytest.mark.parametrize("allowed", [[], ["unlisted"], ["cartesian"] * 2, "cartesian"])
def test_invalid_gates(allowed: Collection[str]) -> None:
    with pytest.raises(ValueError, match="mode"):
        next(
            replay(
                _road().observations(seed=3),
                setup=_setup(),
                eligible=lambda bank, reading: allowed,
            )
        )


def test_absent_switching_means_identity_not_implicit_transfers() -> None:
    setup = _setup()
    frozen = replace(setup, bank=replace(setup.bank, switching=None))
    observations = list(_road().observations(seed=3))
    (report,) = summarize(
        replay(observations, setup=frozen, eligible=lambda bank, reading: {"cartesian"})
    )
    assert report.mean_probabilities[0].probability == 1.0
    with pytest.raises(ValueError, match="no eligible transition from 'cartesian'"):
        next(
            replay(
                observations,
                setup=frozen,
                eligible=lambda bank, reading: {"wheels/low grip"},
            )
        )
    with pytest.raises(ValueError, match="contiguous"):
        next(replay(observations[1:], setup=setup))


def test_time_schedule_uses_previous_endpoint_and_rejects_crossing() -> None:
    setup = _setup()
    names = tuple(m.name for m in setup.bank.modes)
    hold = FixedTransition(names=names, probabilities=np.eye(2))
    jump = FixedTransition(names=names, probabilities=np.array([[0, 1], [0, 1]]))

    def scheduled(t: float) -> NavigationSetup:
        law = ScheduledTransition(
            stages=(Stage(start=0.0, model=hold), Stage(start=t, model=jump))
        )
        return replace(setup, bank=replace(setup.bank, switching=law))

    stream = list(_road().observations(seed=5))
    rows = list(replay(stream, setup=scheduled(0.3)))
    assert [row.estimate.bank.modes[1].probability for row in rows] == [0, 0, 0, 1]
    with pytest.raises(ValueError, match="split prediction"):
        list(replay(stream, setup=scheduled(0.25)))


def test_phase_labels_are_only_for_scoring() -> None:
    original = list(_road().observations(seed=6))
    relabeled = [
        Observation(reference=replace(row.reference, phase=phase), inputs=row.inputs)
        for row, phase in zip(
            original, ["moving", "moving", "rest", "moving"], strict=True
        )
    ]
    setup = _setup()
    actual = list(replay(relabeled, setup=setup))
    for a, b in zip(actual, replay(original, setup=setup), strict=True):
        np.testing.assert_array_equal(
            a.estimate.state.covariance, b.estimate.state.covariance
        )
        assert a.estimate.state.velocity == b.estimate.state.velocity
    segments = summarize(actual)
    assert [s.phase for s in segments] == ["moving", "rest", "moving"]
    assert [s.samples for s in segments] == [2, 1, 1]
    assert [s.seconds for s in segments] == pytest.approx([0.2, 0.1, 0.05])


def test_per_interval_control_on_launch_matches_motion_eskf() -> None:
    mission = flight.Mission(seed=4, powered=True)
    experiment = flight.experiment(mission)
    initial = flight.initial_state(mission.seed)
    inertial = Inertial(gravity=flight.gravity)
    bank = Bank(
        modes=(
            Mode(name="body IMU", probability=1.0, state=initial, model=FreeChain()),
        )
    )
    setup = SensorConfig(
        gyro_density=inertial.gyro_density,
        gyro_walk_std=inertial.gyro_walk,
        accel_walk_std=inertial.accel_walk,
        position_std=inertial.position_std,
        velocity_std=inertial.velocity_std,
        attitude_std=inertial.star_std,
    ).initialize(bank)

    def measured(reading: Inputs, mode: Mode) -> SpecificForce:
        return inertial.model(mode.state, reading)

    rows = list(
        replay(islice(experiment.observations(seed=4), 25), setup=setup, model=measured)
    )
    # The held-sample motion predictor includes position/velocity cross
    # terms that the first-order Solà discretization deliberately omits.
    state = initial
    for row in rows:
        reading = row.inputs
        assert reading.star is None
        state = eskf.predict_motion(
            state,
            model=inertial.model(state, reading),
            gyro=reading.gyro,
            dt=reading.dt,
            gyro_std=inertial.gyro_density / np.sqrt(reading.dt),
            accel_walk_std=inertial.accel_walk,
            gyro_walk_std=inertial.gyro_walk,
        )
        if reading.fix is not None:
            state = eskf.observe_position(
                state, reading.fix.position, std=inertial.position_std
            )
            state = eskf.observe_velocity(
                state, reading.fix.velocity, std=inertial.velocity_std
            )
        np.testing.assert_allclose(
            row.estimate.state.position, state.position, rtol=0, atol=1e-8
        )
        np.testing.assert_allclose(
            row.estimate.state.velocity, state.velocity, atol=1e-10
        )
        np.testing.assert_allclose(
            row.estimate.state.covariance, state.covariance, atol=1e-12
        )
    segment = summarize(rows)[0]
    assert segment.phase is flight.Phase.ASCENT
    assert segment.fixes == 2 and segment.stars == 0


def test_antenna_geometry_and_ordered_joint_innovations() -> None:
    drive = Drive(duration_s=0.5, speed_m_s=0.0, heading_rad=pi / 2)
    sensors = Sensors(
        profile="ideal",
        hz=2,
        fix_period_s=0.5,
        star_period_s=0.5,
        lever_arm=(1.0, 0.0, 0.0),
        position_std=0.0,
        velocity_std=0.0,
        star_std=0.0,
    )
    experiment = Experiment(trajectory=drive, sensors=sensors)
    sample = next(experiment.observations(seed=5))
    fix = sample.inputs.fix
    star = sample.inputs.star
    assert fix is not None and star is not None
    np.testing.assert_allclose(fix.position, [0, 1, 0], atol=1e-14)
    np.testing.assert_allclose(fix.velocity, [0, 0, 0])
    with pytest.raises(ValueError, match="lever arm"):
        replace(sensors, lever_arm=(0.0, np.nan, 0.0))

    prior = replace(road_imm.initial_state(), velocity=(0.0, 0.1, 0.0))
    mode = Mode(name="test", state=prior, probability=1.0, model=FreeChain())
    bank = Bank(modes=(mode,))
    setup = SensorConfig(
        gyro_density=0.001,
        position_std=0.5,
        velocity_std=0.1,
        attitude_std=0.01,
        lever_arm=sensors.lever_arm,
    ).initialize(bank)
    (row,) = replay([sample], setup=setup)
    predicted = bank.advance(
        setup.control(tuple(sample.inputs.gyro), dt=0.5), dt=0.5, transition=np.eye(1)
    )
    state = predicted.estimate()
    # A body-x offset under a small attitude error at the identity changes
    # the measured y by +yaw and z by -pitch.
    h = np.eye(6, 15)
    h[1, 8] = 1
    h[2, 7] = -1
    covariance = h @ state.covariance @ h.T + np.diag([0.25] * 3 + [0.01] * 3)
    innovation = np.array([-1.0, 0.95, 0.0, 0.0, -0.1, 0.0])
    expected = np.linalg.solve(np.linalg.cholesky(covariance), innovation)
    assert row.estimate.pv_white is not None
    np.testing.assert_allclose(row.estimate.pv_white, expected, atol=1e-12)

    # The tracker must use the posterior from both GPS components.
    gps = predicted.update(setup.gps(tuple(fix.position))).update(
        setup.velocity(tuple(fix.velocity))
    )
    corrected = gps.estimate()
    noise = corrected.covariance[6:9, 6:9] + 1e-4 * np.eye(3)
    white = np.linalg.solve(
        np.linalg.cholesky(noise), setup.star(star).residual(corrected)
    )
    assert row.estimate.star_white is not None
    np.testing.assert_allclose(row.estimate.star_white, white)
    (report,) = summarize([row])
    assert report.mean_pv_nis == pytest.approx(expected @ expected)
    assert report.mean_star_nis == pytest.approx(white @ white)
    assert report.stars == report.fixes == 1 and report.pv_dimension == 6


@pytest.mark.parametrize(
    ("position", "velocity"), [(True, False), (False, True), (False, False)]
)
def test_assumed_receivers_are_independent(position: bool, velocity: bool) -> None:
    sensors = Sensors(hz=2, fix_period_s=0.5, star_period_s=0.5)
    experiment = Experiment(trajectory=Drive(duration_s=1.0), sensors=sensors)
    setup = replace(
        _setup(),
        position_std=0.5 if position else None,
        velocity_std=0.1 if velocity else None,
    )
    rows = list(replay(experiment.observations(seed=5), setup=setup))
    assert all(r.inputs.fix is not None and r.inputs.star is not None for r in rows)
    (report,) = summarize(rows)
    assert report.stars == 0 and report.mean_star_nis is None
    if position or velocity:
        assert report.pv_dimension == 3 and report.fixes == 2
        assert report.mean_pv_nis is not None
    else:
        assert report.pv_dimension is None and report.fixes == 0
        assert report.mean_pv_nis is None


def test_deterministic_vertical_speed_preserves_rms_without_full_pv_nees() -> None:
    setup = road_imm.navigation(road_imm.initial_state())
    rolling = replace(setup.bank.modes[1], probability=1.0, process_noise=None)
    configured = replace(setup, bank=Bank(modes=(rolling,)))
    (report,) = summarize(replay(_road().observations(seed=2), setup=configured))
    assert report.mean_pv_nees is None
    assert report.mean_attitude_nees is not None
    assert report.position_m > 0 and report.velocity_m_s > 0
    assert report.mean_probabilities[0].probability == 1.0


def test_predicted_acceleration_uses_fused_velocity_before_endpoint_corrections() -> (
    None
):
    experiment = replace(_road(), sensors=Sensors(hz=10, fix_period_s=0.1))
    setup = road_imm.navigation(road_imm.initial_state())
    bank = setup.bank
    for row in replay(experiment.observations(seed=21), setup=setup):
        dt = row.inputs.dt
        control = setup.control(tuple(row.inputs.gyro), dt=dt)
        predicted = bank.advance(control, dt=dt, start=row.inputs.seconds - dt)
        velocity_change = np.subtract(
            predicted.estimate().velocity, bank.estimate().velocity
        )
        np.testing.assert_allclose(
            row.estimate.acceleration, velocity_change / dt, atol=1e-12
        )
        bank = row.estimate.bank
