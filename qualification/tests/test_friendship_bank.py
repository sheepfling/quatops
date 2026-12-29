"""Paired flight regressions for the IMU-driven navigation bank."""

from dataclasses import replace
from itertools import batched, islice
from pathlib import Path

import numpy as np
import pytest

from qualification import _flight_dynamics as dynamics
from qualification import flight_plots, friendship
from qualification import friendship_bank as study
from qualification._preintegration import Integration
from qualification.friendship import EntryModels, Phase
from qualification.friendship_imu import Aiding, Mission, samples
from qualification.imu_sensitivity import design
from qualification.navigation_scores import evaluate
from quatops.python import hamilton
from quatops_estimation.filtering import MotionAlgorithm
from quatops_estimation.imm import Bank


def test_report_marks_recorded_stage_boundaries() -> None:
    assert flight_plots._separations("") == [150.0]
    first, last = dynamics.LaunchVehicle().stages
    custom = dynamics.LaunchVehicle(
        stages=(replace(first, duration=110), replace(first, duration=90), last)
    )
    mission = Mission(powered=True, vehicle=custom)
    assert flight_plots._separations(mission.vehicle_json()) == [110.0, 200.0]


@pytest.mark.parametrize("profile_noise", [False, True])
def test_complete_imm_flight(profile_noise: bool, tmp_path: Path) -> None:
    path = tmp_path / "flight.npz"
    report = study.run(
        Mission(star_min_altitude_m=0.0),
        profile_noise=profile_noise,
        trace=path if profile_noise else None,
    )
    if profile_noise:
        with np.load(path, allow_pickle=False) as data:
            navigation = evaluate(path)
            assert navigation.flight.stars == sum(s.stars for s in report.scores)
            assert navigation.entry_window is not None
            assert navigation.entry_window.stars == 135
            assert navigation.entry_window.fixes == 300
            np.testing.assert_allclose(
                np.linalg.norm(data["delta_rotation_wxyz"], axis=1), 1
            )
            assert np.isfinite(data["delta_velocity"]).all()
            assert np.isfinite(data["delta_position"]).all()
            assert (data["integration_variance"] >= 0).all()
            assert data["version"] == 4
            assert not data["adaptive_intervals"]
            assert data["canopy_noise"] == report.canopy_noise
            assert data["phase_refresh"] == report.rates.phase
            assert data["mode_refresh"] == report.rates.drag
            dt = np.diff(data["seconds"], prepend=0.0)
            assert data["covariance"].shape == (7503, 15, 15)
            for key in ("prior", "posterior"):
                np.testing.assert_allclose(data[key].sum(axis=1), 1)
            assert np.isfinite(data["pv_white"][:, 0]).sum() == sum(
                s.fixes for s in report.scores
            )
            assert np.isfinite(data["star_white"][:, 0]).sum() == sum(
                s.stars for s in report.scores
            )
            for score in report.scores:
                rows = data["phase"] == score.phase
                assert navigation.phases[score.phase].attitude_deg == pytest.approx(
                    score.attitude_deg
                )
                assert navigation.phases[score.phase].pv_nees == pytest.approx(
                    score.mean_pv_nees
                )
                assert data["pv_nees"][rows][-1] == pytest.approx(score.pv_nees)
                assert data["attitude_nees"][rows][-1] == pytest.approx(
                    score.attitude_nees
                )
                fixes = data["pv_white"][rows]
                fixes = fixes[np.isfinite(fixes[:, 0])]
                assert score.mean_pv_nis == pytest.approx(
                    np.mean(np.sum(fixes**2, axis=1))
                )
                assert score.mean_pv_nees == pytest.approx(
                    np.average(data["pv_nees"][rows], weights=dt[rows])
                )
                assert score.peak_velocity_m_s == pytest.approx(
                    np.linalg.norm(data["error"][rows, 3:6], axis=1).max()
                )
                last = fixes[-1]
                assert last @ last == pytest.approx(score.pv_nis)
        with pytest.raises(ValueError, match="distinct"):
            flight_plots.render([path, path], tmp_path)
        flight_plots.render([path], tmp_path, formats=())
        assert (tmp_path / "flight.pdf").read_bytes().startswith(b"%PDF")
    else:
        assert not path.exists()
    assert report.profile_noise is profile_noise
    assert [s.phase for s in report.scores] == list(Phase)
    assert sum(s.samples for s in report.scores) == 72725
    assert sum(s.fixes for s in report.scores) == 7272 - 60
    assert sum(s.stars for s in report.scores) == 3636 - 15
    assert report.scores[-1].altitude_m == pytest.approx(0.0, abs=1e-5)
    assert not report.premature_canopy
    assert report.ignition_s == report.cutoff_s == 1.0
    assert report.drag_s is not None and 0 < report.drag_s < 1200
    assert report.deployment_s == 0.5
    for s in report.scores:
        assert s.position_m < 2
        assert s.velocity_m_s < 0.25
        assert s.attitude_deg < (0.12 if profile_noise else 0.5)
        assert s.acceleration_m_s2 < (0.05 if profile_noise else 0.1)
        assert s.pv_nis is not None and s.pv_nis >= 0
        assert s.pv_nees >= 0 and s.attitude_nees >= 0


@pytest.mark.parametrize("algorithm", ["ekf", "ckf", "ukf", "hybrid"])
@pytest.mark.parametrize("profile_noise", [False, True])
def test_launch_predictions(algorithm: MotionAlgorithm, profile_noise: bool) -> None:
    mission = Mission()
    batch = list(islice(samples(mission), mission.hz))
    bank = study._initial(mission, algorithm, False, profile_noise)
    block = study._Block(
        start=bank.estimate(),
        integration=Integration(profile=mission.profile) if profile_noise else None,
    )
    for sample in batch:
        block.add(sample)
    model = block.model()
    normal = study._advance(bank, block, (Phase.ASCENT,), model)
    root = study._advance(
        study._initial(mission, algorithm, True, profile_noise),
        block,
        (Phase.ASCENT,),
        model,
    )
    for prediction in [normal, root]:
        assert prediction.dominant.name == Phase.ASCENT
        assert prediction.dominant.algorithm == algorithm
    np.testing.assert_allclose(
        root.estimate().covariance, normal.estimate().covariance, atol=1e-9
    )
    np.testing.assert_allclose(
        root.estimate().velocity, normal.estimate().velocity, atol=1e-8
    )


@pytest.mark.parametrize(
    ("family", "midpoint_s"),
    [(EntryModels.CSAC, 0.0), (EntryModels.CVAC, 0.0), (EntryModels.CSAC, 0.25)],
)
def test_body_drag_jacobian(family: EntryModels, midpoint_s: float) -> None:
    bank = study._initial(Mission(), "ekf", False, entry_models=family)
    capsule = next(m for m in bank.modes if friendship._phase(m) == Phase.ENTRY)
    state = replace(
        capsule.state,
        position=(6381000.0, 0.0, 0.0),
        velocity=(-85.0, 485.0, 2.0),
        attitude=hamilton.from_rotvec([0.2, 0.3, -0.8]),
    )
    reading = study._AirReading(
        reading=np.zeros(3), covariance=np.eye(3), midpoint_s=midpoint_s
    )
    jac = reading.jacobian(state)
    for i in range(state.dimension):
        delta = np.eye(state.dimension)[i] * (0.01 if i < 3 else 1e-6)
        derivative = (
            reading.residual(state.plus(-delta)) - reading.residual(state.plus(delta))
        ) / (2 * delta[i])
        np.testing.assert_allclose(jac[:, i], derivative, rtol=1e-5, atol=1e-7)


def test_noiseless_profile_requires_fixed_observation_noise() -> None:
    with pytest.raises(ValueError, match="nonzero accelerometer"):
        study.run(Mission(profile="ideal"), profile_noise=True)


def test_lifting_truth_is_transverse_and_reverses_bank() -> None:
    p = np.array([6440000.0, 0.0, 0.0])
    forces = []
    for speed in [6800.0, 4800.0]:
        flow = np.array([-200.0, speed, 0.0])
        lift = friendship._lift(p, flow, 20.0)
        assert lift @ flow == pytest.approx(0.0, abs=1e-8)
        assert np.linalg.norm(lift) == pytest.approx(4.4)
        forces.append(lift)
    assert forces[0][2] * forces[1][2] < 0
    assert not np.any(friendship._lift(p, np.array([0.0, 700.0, 0.0]), 20.0))
    with pytest.raises(ValueError, match="inflation"):
        friendship.Conditions(inflation_s=-1)


def test_family_mass_and_drag_rejection() -> None:
    bank = study._initial(Mission(), "ekf", False, entry_models=EntryModels.BOTH)
    switching = friendship._FlightSwitching(
        available=(Phase.COAST, Phase.ENTRY), rates=friendship.FlightRates()
    )
    matrix = switching.matrix(bank.modes, dt=1.0)
    np.testing.assert_allclose(matrix.sum(axis=1), 1.0)
    # Ascent has left the active set. The entry family split is symmetric.
    assert matrix[0, 1] == pytest.approx(0.5)
    for key in ["drag", "vtc_v"]:
        members = [
            i
            for i, m in enumerate(bank.modes)
            if key in m.state.parameters and friendship._phase(m) == Phase.ENTRY
        ]
        assert matrix[0, members].sum() == pytest.approx(0.25)
        m = bank.modes[members[0]]
        bad = replace(
            m,
            state=replace(
                m.state,
                parameters={**m.state.parameters, key: -m.state.parameters[key]},
            ),
            probability=1.0,
        )
        assert study._dissipative(bank, replace(bank, modes=(bad,))) is bank
        mixed = replace(
            bank,
            modes=(
                replace(bad, probability=0.9),
                replace(m, probability=0.1, name="valid"),
            ),
        )
        assert study._dissipative(bank, mixed).modes[1].probability == 1.0


def test_sensor_gates_use_estimate_and_block_load() -> None:
    bank = study._initial(Mission(), "ekf", False, entry_models=EntryModels.BOTH)
    block = study._Block(start=bank.estimate(), dt=1.0)
    assert study._observed(bank, block) == (Phase.ASCENT,)
    block.start = replace(block.start, position=(friendship._R + 200000.0, 0.0, 0.0))
    assert study._observed(bank, block) == (Phase.COAST,)
    coast = replace(bank, modes=(replace(bank.modes[1], probability=1.0),))
    block.impulse[1] = -3.0
    assert study._observed(coast, block) == (Phase.COAST, Phase.RETRO)


@pytest.mark.parametrize("lifting", [False, True])
@pytest.mark.parametrize("algorithm", ["ekf", "ckf", "ukf", "hybrid"])
@pytest.mark.parametrize("root", [False, True])
def test_entry_competition_on_independent_force(
    lifting: bool, algorithm: MotionAlgorithm, root: bool
) -> None:
    bank = study._initial(Mission(), algorithm, root, entry_models=EntryModels.BOTH)
    altitude = 55_000.0
    v = np.array([-200.0, 5400.0, 0.0])
    position = np.array([friendship._R + altitude, 0.0, 0.0])
    velocity = v + np.cross([0.0, 0.0, friendship._SPIN], position)
    coast = bank.modes[1]
    state = replace(
        coast.state,
        position=tuple(position),
        velocity=tuple(velocity),
        attitude=(1.0, 0.0, 0.0, 0.0),
        covariance=np.eye(15) * 1e-9,
    )
    bank = replace(
        bank,
        modes=tuple(
            replace(
                m, probability=float(m is coast), state=state if m is coast else m.state
            )
            for m in bank.modes
        ),
    )
    drag = -0.002 * friendship._CAPSULE.density(altitude) * np.linalg.norm(v) * v
    force = (
        drag + friendship._lift(position, v, float(np.linalg.norm(drag)))
        if lifting
        else drag
    )
    block = study._Block(start=state, dt=0.1, impulse=force * 0.1)
    post = study._advance(bank, block, study._observed(bank, block), block.model())
    mass = sum(m.probability for m in post.modes if "vtc_v" in m.state.parameters)
    assert mass > 0.9 if lifting else mass < 0.1


def _descending(algorithm: MotionAlgorithm, root: bool, altitude: float) -> Bank:
    bank = study._initial(Mission(), algorithm, root, estimate_inflation=True)
    capsule = next(m for m in bank.modes if friendship._phase(m) == Phase.ENTRY)
    radius = friendship._R + altitude
    state = replace(
        capsule.state,
        position=(radius, 0.0, 0.0),
        velocity=(-70.0, friendship._SPIN * radius, 0.0),
        attitude=(1.0, 0.0, 0.0, 0.0),
        covariance=np.diag([1e-8] * 15 + [1e-9]),
    )
    return replace(
        bank,
        modes=tuple(
            replace(
                m,
                probability=float(m is capsule),
                state=state if m is capsule else m.state,
            )
            for m in bank.modes
        ),
    )


@pytest.mark.parametrize("algorithm", ["ekf", "ckf", "ukf", "hybrid"])
@pytest.mark.parametrize("root", [False, True])
def test_opening_from_partial_drag(algorithm: MotionAlgorithm, root: bool) -> None:
    # Default mission declares instantaneous deployment. Supply a partial
    # load independently, without a deployment epoch or a truth ramp.
    altitude = 3600.0
    bank = _descending(algorithm, root, altitude)
    dt = 0.1
    load = 0.006 * friendship._CAPSULE.density(altitude) * 70**2
    block = study._Block(
        start=bank.estimate(), dt=dt, impulse=np.array([load * dt, 0.0, 0.0])
    )
    post = study._advance(bank, block, study._observed(bank, block), block.model())
    assert post.dominant.name == "chute/inflating"
    assert post.dominant.probability > 0.9
    assert post.dominant.state.parameters["drag"] == pytest.approx(0.006, rel=0.1)
    assert post.estimate().velocity[0] == pytest.approx(
        -70.0 + dt * (load - 9.8), abs=0.15
    )
    np.linalg.cholesky(post.estimate().covariance)


@pytest.mark.parametrize(
    ("adaptive", "duration"),
    [(False, 5.0), (True, 0.0), (True, 2.0), (True, 5.0), (True, 9.0)],
)
def test_canopy_handoff_with_interval_impulses(adaptive: bool, duration: float) -> None:
    bank = _descending("ekf", False, 3000.0)
    nav = bank.estimate()
    # No angular rate or control torque. World and sensor axes remain aligned.
    start = dynamics.initial()
    start[:3] = nav.position
    start[3:6] = nav.velocity
    arc = dynamics._arc(
        start, Phase.CHUTE, friendship.Conditions(inflation_s=duration), 500
    )
    truth = arc.evaluate(np.arange(151) / 10)
    base = next(samples(Mission()))
    stream = (
        replace(base, force=impulse * 10)
        for impulse in np.diff(truth[dynamics._DV], axis=1).T
    )
    i = 0
    for interval in study._intervals(batched(stream, 5), adaptive=adaptive):
        i += len(interval.samples)
        block = study._Block(
            start=bank.estimate(),
            dt=len(interval.samples) / 10,
            impulse=np.sum([s.force for s in interval.samples], axis=0) / 10,
        )
        bank = study._advance(
            bank,
            block,
            study._observed(bank, block),
            block.model(),
            canopy_force_floor=0.003 if adaptive else None,
        )
        velocity = truth[dynamics._V, i]
        if interval.aid and i % 10 == 0:
            bank = bank.observe_velocity(velocity, std=0.15)
        error = np.linalg.norm(bank.estimate().velocity - velocity)
        assert error < (1.5 if not adaptive and i == 5 else 0.75)
        if duration == 5 and i == 25:
            assert bank.dominant.name == "chute/inflating"
    assert i == 150
    assert bank.dominant.state_group == Phase.CHUTE


def test_adaptive_intervals_preserve_samples_and_aiding_grid() -> None:
    base = next(samples(Mission()))
    loads = [10.0, 10.0, 10.0, 10.0, 11.0, 13.0, 16.0, 16.0, 16.0, 16.0, 16.0, 16.0]
    stream = [
        replace(base, seconds=(i + 1) / 10, force=np.array([load, 0.0, 0.0]))
        for i, load in enumerate(loads)
    ]
    batches = [tuple(stream[i : i + 3]) for i in range(0, len(stream), 3)]
    fixed = list(study._intervals(iter(batches), adaptive=False))
    assert [x.samples for x in fixed] == batches
    adaptive = list(study._intervals(iter(batches), adaptive=True))
    # One within-block rise, one at the boundary, then steady again.
    assert [len(x.samples) for x in adaptive] == [3, 1, 1, 1, 1, 1, 1, 3]
    assert [s for x in adaptive for s in x.samples] == stream
    assert [x.samples[-1] for x in adaptive if x.aid] == [b[-1] for b in batches]


def test_canopy_noise_is_local_to_steady_modes() -> None:
    baseline = study._initial(Mission(), "ekf", False, estimate_inflation=True)
    tuned = study._initial(
        Mission(), "ekf", False, estimate_inflation=True, canopy_noise=1e-4
    )
    for a, b in zip(baseline.modes, tuned.modes, strict=True):
        if a.process_noise is None:
            assert b.process_noise is None
            continue
        assert b.process_noise is not None
        if b.state_group == Phase.CHUTE:
            assert b.process_noise(0.5)[3, 3] == pytest.approx(5e-5)
        else:
            np.testing.assert_array_equal(a.process_noise(0.5), b.process_noise(0.5))
    for invalid in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError):
            study._initial(Mission(), "ekf", False, canopy_noise=invalid)
        with pytest.raises(ValueError, match="force floor"):
            study.run(Mission(), canopy_force_floor=invalid)


def test_ballistic_gate_distinguishes_a_descending_orbit() -> None:
    state = study._initial(Mission(), "ekf", False, False).estimate()
    radius = friendship._R + 200000
    circular = np.sqrt(friendship._MU / radius)

    def descending(radial: float, scale: float) -> bool:
        return study._descending_to_entry(
            replace(
                state,
                position=(radius, 0.0, 0.0),
                velocity=(radial, float(scale * circular), 0.0),
            )
        )

    assert not descending(-1, 1)
    assert not descending(5, 0.98)
    assert descending(-5, 0.98)


def test_matched_aiding(tmp_path: Path) -> None:
    trials = list(design(tmp_path))
    assert len({trial.trace for trial in trials}) == 18
    sample = replace(next(samples(Mission())), phase=Phase.ENTRY)
    for age in (599.9, 600.0, 629.9, 630.0, 899.9, 900.0):
        point = replace(sample, phase_seconds=age)
        for schedule in Aiding:
            assert schedule.withheld(point, tracker=True) == (
                600 <= age < (630 if schedule is Aiding.STANDARD else 900)
            )
            assert schedule.withheld(point, tracker=False) == (
                schedule is Aiding.UNAIDED and 600 <= age < 900
            )


def test_flight_rates_can_hold_competition_without_reconfiguring_truth() -> None:
    bank = _descending("ekf", False, 3000.0)
    block = study._Block(
        start=bank.estimate(), dt=0.1, impulse=np.array([0.5, 0.0, 0.0])
    )
    allowed = (Phase.ENTRY, Phase.CHUTE)
    rates = friendship.FlightRates(phase=0.0, drag=0.0)
    held = study._advance(bank, block, allowed, block.model(), rates=rates)
    assert isinstance(held.switching, friendship._FlightSwitching)
    assert held.switching.rates is rates
    assert held.dominant.name == bank.dominant.name
    assert held.dominant.probability == 1.0
    opened = study._advance(bank, block, allowed, block.model())
    assert any(
        friendship._phase(m) == Phase.CHUTE and m.probability > 0 for m in opened.modes
    )
