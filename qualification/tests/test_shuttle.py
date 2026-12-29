"""Independent checks of the staged stack, gliding return and navigation replay."""

from dataclasses import replace
from json import loads
from math import atan2, degrees
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError
from scipy.spatial.transform import Rotation

from qualification import shuttle as vehicle
from qualification import shuttle_movie
from qualification._shuttle_trace import Flight
from qualification.experiment import Sensors
from qualification.orbital import MU, RADIUS, SPIN, gravity, surface_velocity
from qualification.shuttle import Phase, Plan, Shuttle
from qualification.shuttle_report import preview, render
from qualification.shuttle_study import Study, run
from qualification.winged import ENTRY_M, Runway
from quatops.numpy.hamilton.wxyz import boxminus, from_xyzw


@pytest.fixture(scope="module")
def arcs() -> dict[Phase, vehicle._Arc]:
    stack = Shuttle()
    return {a.phase: a for a in vehicle._arcs(stack, vehicle._Ascent(stack))}


def test_staging_keeps_motion_and_discards_only_dry_hardware(
    arcs: dict[Phase, vehicle._Arc],
) -> None:
    stack = Shuttle()
    assert list(arcs) == list(Phase)
    last = np.concatenate(
        [
            stack.initial_position,
            surface_velocity(stack.initial_position),
            np.zeros(3),
            [2030000.0, 0.0],
        ]
    )
    seconds = 0.0
    for phase, arc in arcs.items():
        assert arc.start == pytest.approx(seconds)
        start, end = arc.evaluate(np.array([0.0, arc.duration])).T
        np.testing.assert_allclose(start, last, atol=1e-5, rtol=1e-10)
        if phase == Phase.BOOST:
            assert arc.duration == stack.boosters.duration_s
            assert np.linalg.norm(end[:3]) - RADIUS == pytest.approx(49700, abs=20)
            # Both motor groups have consumed propellant.
            assert start[9] - end[9] > stack.boosters.propellant_kg
            end[9] -= stack.boosters.dry_kg
        elif phase == Phase.MAIN:
            assert arc.start + arc.duration == stack.main.duration_s
            assert np.linalg.norm(end[:3]) - RADIUS == pytest.approx(118500, abs=20)
            assert end[9] == pytest.approx(
                stack.main.dry_kg + stack.orbiter.mass_kg, abs=0.01
            )
        elif phase == Phase.TANK:
            assert start[9] == end[9]
            end[9] -= stack.main.dry_kg
        elif phase in (Phase.OMS1, Phase.OMS2, Phase.DEORBIT):
            assert start[9] - end[9] == pytest.approx(
                stack.orbiter.flow_kg_s * arc.duration
            )
            direction = (end[6:9] - start[6:9]) @ start[3:6]
            assert direction < 0 if phase == Phase.DEORBIT else direction > 0
        else:
            assert start[9] == end[9]
        seconds += arc.duration
        last = end


def test_inserted_orbit_closes_before_phasing_coast(
    arcs: dict[Phase, vehicle._Arc],
) -> None:
    arc = arcs[Phase.ORBIT]
    period = arc.duration - Plan().phasing_s
    assert 5300 < period < 5450
    orbit = arc.evaluate(np.linspace(0, period, 361)).T
    p, v = orbit[:, :3], orbit[:, 3:6]
    r = np.linalg.norm(p, axis=1)
    assert r.min() - RADIUS > 249000
    assert r.max() - RADIUS < 253000
    np.testing.assert_allclose(orbit[0], orbit[-1], rtol=0, atol=0.01)
    energy = 0.5 * np.sum(v * v, axis=1) - MU / r
    np.testing.assert_allclose(energy, energy[0], rtol=1e-10)
    angular = np.cross(p, v)
    np.testing.assert_allclose(angular - angular[0], 0, atol=1.0)
    np.testing.assert_allclose(orbit[:, 6:9] - orbit[0, 6:9], 0, atol=1e-10)


def test_lift_reverses_and_glide_only_dissipates_energy(
    arcs: dict[Phase, vehicle._Arc],
) -> None:
    for phase, gate in {
        Phase.RETURN: ENTRY_M,
        Phase.ENTRY: 24000.0,
        Phase.ALIGNMENT: 3048.0,
        Phase.APPROACH: 533.0,
        Phase.FLARE: 0.0,
    }.items():
        arc = arcs[phase]
        states = arc.evaluate(np.linspace(0, arc.duration, 301)).T
        p, v = states[:, :3], states[:, 3:6]
        radius = np.linalg.norm(p, axis=1)
        assert radius[-1] - RADIUS == pytest.approx(gate, abs=1e-4)
        rotating = np.cross([0.0, 0.0, SPIN], p)
        relative = v - rotating
        # In the rotating frame lift does no work. Include centrifugal potential.
        energy = 0.5 * np.sum(relative**2 - rotating**2, axis=1) - MU / radius
        if phase == Phase.RETURN:
            np.testing.assert_allclose(energy, energy[0], atol=0.001, rtol=0)
            continue
        assert np.all(np.diff(energy) < 0)
        if phase == Phase.ENTRY:
            bank = states[:, 10]
            assert bank.min() < -1 and bank.max() > 1
            assert np.count_nonzero(np.diff(np.sign(bank[np.abs(bank) > 0.05]))) == 3
        if phase in (Phase.APPROACH, Phase.FLARE):
            horizontal = np.linalg.norm(np.cross(relative, p), axis=1)
            angle = degrees(atan2(relative[-1] @ p[-1], horizontal[-1]))
            assert angle == pytest.approx(
                -20.0 if phase == Phase.APPROACH else -1.0, abs=0.6
            )


def test_body_frame_and_specific_impulse_are_continuous(
    arcs: dict[Phase, vehicle._Arc],
) -> None:
    stack = Shuttle()
    attitudes = vehicle._guidance(stack, vehicle._Ascent(stack), list(arcs.values()))
    np.testing.assert_allclose(
        attitudes(0.0).apply([1.0, 0.0, 0.0]),
        stack.initial_position / RADIUS,
        atol=1e-12,
    )
    for phase, arc in arcs.items():
        t = 0.5 * arc.duration
        epsilon = 1.0e-3
        before, mid, after = arc.evaluate(t + np.array([-epsilon, 0.0, epsilon])).T
        measured = (after[6:9] - before[6:9]) / (2 * epsilon)
        dv = (after[3:6] - before[3:6]) / (2 * epsilon)
        np.testing.assert_allclose(dv - measured, gravity(mid[:3]), atol=1e-6)
        epoch = t + arc.start
        body = attitudes(epoch)
        rate = (
            attitudes(epoch - epsilon).inv() * attitudes(epoch + epsilon)
        ).as_rotvec() / (2 * epsilon)
        np.testing.assert_allclose(rate, attitudes(epoch, 1), atol=1.0e-7)
        if phase in (Phase.OMS1, Phase.OMS2, Phase.DEORBIT):
            # All powered orbital burns are along body +X, including retrograde.
            np.testing.assert_allclose(
                body.inv().apply(measured),
                [stack.orbiter.thrust_n / mid[9], 0.0, 0.0],
                atol=1e-7,
            )
        if phase in (Phase.ENTRY, Phase.ALIGNMENT, Phase.APPROACH, Phase.FLARE):
            rel = mid[3:6] - surface_velocity(mid[:3])
            assert measured @ rel < 0.0
            assert abs(body.inv().apply(rel)[1]) < 1.0e-2
        # A staging event must not reset the body frame.
        relative = attitudes(arc.start).inv() * attitudes(arc.start + epsilon)
        assert relative.magnitude() < 2.0e-4


def test_fixed_strip_contact_and_real_miss(arcs: dict[Phase, vehicle._Arc]) -> None:
    arc = arcs[Phase.FLARE]
    end = arc.evaluate(np.array([arc.duration]))[:, 0]
    t = arc.start + arc.duration
    strip = Runway()
    c = strip.contact(end[:3], end[3:6], t)
    assert c.on_runway
    assert 500 < c.along_m < 800 and abs(c.cross_m) < 25
    assert 96 < c.ground_speed_m_s < 108 and 1 < c.sink_m_s < 2.5
    assert abs(c.heading_error_deg) < 0.2
    assert (
        not replace(strip, longitude_deg=-80.69).contact(end[:3], end[3:6], t).on_runway
    )
    with pytest.raises(ValueError, match="sea-level"):
        strip.contact(1.01 * end[:3], end[3:6], t)


def test_mistimed_deorbit_preview_does_not_retarget(tmp_path: Path) -> None:
    late = replace(Plan(), phasing_s=Plan().phasing_s + 1.0)
    result = preview(Study(vehicle=Shuttle(plan=late)), tmp_path)
    assert not result.on_runway and abs(result.cross_m) > 4000
    assert (tmp_path / "flight.pdf").read_bytes().startswith(b"%PDF")
    assert not (tmp_path / "trace.npz").exists()
    assert (
        Study.model_validate_json((tmp_path / "study.json").read_bytes()).vehicle.plan
        == late
    )


def test_replan_for_another_airframe_keeps_the_strip_and_instruments() -> None:
    original = Study.model_validate_json(
        '{"vehicle":{"orbiter":{"airframe":{"area_m2":252.0}}}}'
    )
    assert not original.vehicle.contact(original.runway).on_runway
    with pytest.raises(ValueError, match="inside the strip"):
        original.refit(aim_m=original.runway.length_m)
    refitted = original.refit()
    assert refitted.runway == original.runway
    assert refitted.sensors == original.sensors
    assert refitted.navigation == original.navigation
    assert refitted.vehicle.orbiter == original.vehicle.orbiter
    assert refitted.vehicle.plan != original.vehicle.plan
    assert original.vehicle.plan == Plan()
    replayed = Study.model_validate_json(refitted.model_dump_json())
    landing = replayed.vehicle.contact(replayed.runway)
    assert landing.on_runway
    assert abs(landing.cross_m) < 1 and abs(landing.along_m - 670.0) < 1


def test_study_round_trip_and_independent_substitution() -> None:
    default = Study()
    assert Study.model_validate_json(default.model_dump_json()) == default
    other = Study.model_validate_json(
        '{"sensors":{"profile":"ideal","hz":12},"vehicle":{"orbiter":{"airframe":{"area_m2":252.0}}}}'
    )
    assert other.sensors != default.sensors and other.vehicle != default.vehicle
    assert other.navigation == default.navigation
    assert other.runway == default.runway
    for invalid in (
        '{"vehicle":{"plan":{"orbits":0}}}',
        '{"vehicle":{"plan":{"phasing":5}}}',
        '{"star_min_altitude_m":-1}',
        '{"runway":{"width_m":0}}',
    ):
        with pytest.raises(ValidationError):
            Study.model_validate_json(invalid)
    with pytest.raises(ValueError, match="separate"):
        Shuttle(boosters=replace(default.vehicle.boosters, duration_s=600.0))
    with pytest.raises(ValueError, match="perigee"):
        list(Shuttle(plan=Plan(oms2_s=1.0))(2))


def test_complete_sensor_only_reconstruction(tmp_path: Path) -> None:
    study = Study(sensors=Sensors(hz=2))
    score = run(study, output=tmp_path)
    assert score.contact.on_runway
    assert [s.phase for s in score.segments] == list(Phase)
    assert all(s.position_m < 3.0 and s.velocity_m_s < 0.2 for s in score.segments)
    assert all(
        s.attitude_deg < 1.0 and s.acceleration_m_s2 < 0.1 for s in score.segments
    )
    assert loads((tmp_path / "scores.json").read_text())["contact"]["on_runway"]
    assert Study.model_validate_json((tmp_path / "study.json").read_bytes()) == study
    with np.load(tmp_path / "trace.npz", allow_pickle=False) as d:
        t = d["seconds"]
        dt = d["dt"]
        assert np.all((dt > 0) & (dt <= 0.5 + 1e-10))
        np.testing.assert_allclose(np.diff(t, prepend=0.0), dt, atol=1e-10)
        assert t[-1] == score.contact.seconds
        star = np.isfinite(d["star_wxyz"][:, 0])
        h = np.linalg.norm(d["position"], axis=1) - RADIUS
        assert np.all(h[star] >= study.star_min_altitude_m)
        assert star[d["phase"] == "main"].any() and star[d["phase"] == "entry"].any()
        np.testing.assert_array_equal(star, np.isfinite(d["star_nis"]))
        assert star.sum() == sum(s.stars for s in score.segments) == score.flight.stars
        assert score.flight.samples == len(t)
        assert score.flight.mean_star_nis == pytest.approx(np.nanmean(d["star_nis"]))
        assert score.flight.mean_pv_nis == pytest.approx(np.nanmean(d["pv_nis"]))
        assert score.flight.mean_attitude_nees == pytest.approx(
            np.average(d["attitude_nees"], weights=dt)
        )
        assert score.flight.position_m == pytest.approx(
            np.sqrt(np.average(np.sum(d["error"][:, :3] ** 2, axis=1), weights=dt))
        )
        assert score.flight.mean_probabilities[0].probability == pytest.approx(
            np.average(d["posterior"][:, 0], weights=dt)
        )
        np.testing.assert_allclose(d["posterior"].sum(axis=1), 1.0, atol=1e-10)
        assert np.all(d["variance"] > 0)
        assert np.all(np.isfinite(d["pv_nees"]))
        assert np.all(np.isfinite(d["attitude_nees"]))
        np.testing.assert_allclose(
            boxminus(from_xyzw(d["attitude_xyzw"]), d["estimate_wxyz"], frame="body"),
            d["error"][:, 6:9],
            atol=1e-12,
        )
        measured = d["posterior"][:, list(d["modes"]).index("specific force")]
        assert np.all(measured[d["phase"] == "boost"] == 1)
        assert np.mean(measured[d["phase"] == "orbit"]) < 0.1
        assert np.all(measured[d["phase"] == "flare"] == 1)
        _check_movie(Flight.from_trace(d))
    assert render(tmp_path) == score.contact
    assert (tmp_path / "flight.pdf").is_file()
    for name in ("flight", "landing", "navigation", "consistency"):
        assert (tmp_path / f"{name}.png").stat().st_size > 1000


def _check_movie(flight: Flight) -> None:
    indices = shuttle_movie._frames(flight)
    assert indices[0] == 0 and indices[-1] == len(flight.time) - 1
    assert np.all(np.diff(indices) >= 0)
    assert all(flight.end(p) in indices for p in Phase)
    local = shuttle_movie._local(flight, indices)
    np.testing.assert_allclose(np.linalg.det(local), 1.0, atol=1.0e-12)
    inertial = Rotation.from_quat(flight.attitude[indices]).as_matrix()
    np.testing.assert_allclose(
        local[:, 2], np.einsum("ni,nij->nj", flight.up[indices], inertial), atol=1.0e-12
    )
    assert local[0, 2, 0] > 0.999 and local[-1, 0, 0] > 0.95
    assert shuttle_movie._surface(flight, -1, local[-1])
    assert not shuttle_movie._surface(flight, flight.end(Phase.ALIGNMENT), local[-1])
    assert (
        len(shuttle_movie._mesh(Phase.BOOST).faces)
        > len(shuttle_movie._mesh(Phase.MAIN).faces)
        > len(shuttle_movie._mesh(Phase.ORBIT).faces)
    )
