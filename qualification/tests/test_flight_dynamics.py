"""Physical and sensor invariants for the integrated synthetic mission."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from qualification import _flight_dynamics as dynamics
from qualification import friendship as flight
from qualification.friendship import Conditions, Phase
from qualification.friendship_bank import _split_burn_edges
from qualification.friendship_imu import Mission, samples
from quatops.numpy.hamilton.wxyz import to_xyzw


def test_powered_insertion_conservation_and_handoffs() -> None:
    arcs = list(dynamics.arcs(Conditions(orbits=1, lifting=True, inflation_s=5)))
    assert [a.phase for a in arcs] == [Phase.ASCENT, *Phase]
    last = dynamics.initial()
    for arc in arcs:
        start, mid, end = arc.evaluate(
            np.array([0.0, arc.duration / 2, arc.duration])
        ).T
        np.testing.assert_allclose(start, last, atol=1e-8, rtol=1e-12)
        last = end
        assert np.linalg.norm(mid[6:10]) == pytest.approx(1.0, abs=1e-8)
        if arc.phase == Phase.COAST:
            assert arc.duration == pytest.approx(5370.30, abs=0.05)
            orbit = arc.evaluate(np.linspace(0, arc.duration, 101)).T
            p = orbit[:, :3]
            v = orbit[:, 3:6]
            r = np.linalg.norm(p, axis=1)
            assert r.min() - flight._R == pytest.approx(200000.0, abs=1.0)
            assert r.max() - flight._R == pytest.approx(300000.0, abs=1.0)
            momentum = np.cross(p, v)
            np.testing.assert_allclose(momentum - momentum[0], 0.0, atol=2.0)
            energy = 0.5 * np.sum(v * v, axis=1) - flight._MU / r
            np.testing.assert_allclose(energy, energy[0], rtol=1e-9)
            n = momentum[0]
            assert np.rad2deg(np.arccos(n[2] / np.linalg.norm(n))) == pytest.approx(
                33.0, abs=0.02
            )
            np.testing.assert_allclose(end[:6], start[:6], atol=0.01, rtol=0)
            np.testing.assert_allclose(end[13:], start[13:], atol=1e-10)
        elif arc.phase == Phase.ENTRY:
            assert np.linalg.norm(end[:3]) - flight._R == pytest.approx(
                3000.0, abs=1e-5
            )
    assert np.linalg.norm(last[:3]) == pytest.approx(flight._R, abs=1e-5)


def test_torque_and_integrated_attitude_drive_thrust() -> None:
    arc = next(dynamics.arcs(Conditions()))
    dt = 1e-3
    before, mid, after = arc.evaluate(np.array([60.0 - dt, 60.0, 60.0 + dt])).T
    r = Rotation.from_quat(to_xyzw(np.array([before, mid, after])[:, 6:10]))
    np.testing.assert_allclose(
        (r[0].inv() * r[2]).as_rotvec() / (2 * dt), mid[10:13], atol=1e-7
    )
    derivative = (after - before) / (2 * dt)
    stage = dynamics._STAGES[0]
    mass = stage.mass - stage.flow * 60
    v = mid[3:6] - np.cross([0.0, 0.0, flight._SPIN], mid[:3])
    rho = flight._ASCENT.density(np.linalg.norm(mid[:3]) - flight._R)
    thrust = derivative[13:] * mass + 2 * rho * np.linalg.norm(v) * v
    np.testing.assert_allclose(
        thrust, r[1].apply([stage.exhaust * stage.flow, 0.0, 0.0]), rtol=1e-6
    )
    inertia = np.array([2.0, 3.0, 4.0])
    omega = np.array([0.4, 0.7, -0.5])
    rate = dynamics._body_rate(omega, inertia, np.zeros(3))
    assert np.linalg.norm(rate) > 0
    assert (inertia * omega) @ rate == pytest.approx(0.0)


def test_sensor_edges_are_independent_of_phase_labels() -> None:
    first = next(samples(Mission(hz=10, profile="ideal")))
    coast = replace(first, force=np.zeros(3))
    burn = replace(first, force=np.array([0.0, -3.3, 0.0]))
    blocks = list(_split_burn_edges((coast, coast, burn, burn, coast)))
    assert [len(b) for b in blocks] == [2, 2, 1]
    assert len(list(_split_burn_edges((coast, replace(coast, phase=Phase.RETRO))))) == 1


def test_powered_sensor_stream_across_cutoff() -> None:
    mission = Mission(powered=True, profile="ideal", hz=2)
    previous = Rotation.identity()
    elapsed = 0.0
    for sample in samples(mission):
        assert sample.seconds == pytest.approx(elapsed + sample.dt)
        elapsed = sample.seconds
        attitude = previous * Rotation.from_rotvec(sample.dt * sample.gyro)
        assert (attitude.inv() * sample.attitude).magnitude() < 1e-9
        previous = sample.attitude
        assert sample.body_rate is not None
        if sample.phase == Phase.COAST:
            np.testing.assert_allclose(sample.force, 0.0, atol=1e-10)
        if sample.phase == Phase.RETRO:
            assert sample.force[1] == pytest.approx(-5000 / 1500, abs=0.002)
            break
    else:
        pytest.fail("powered trajectory did not reach retrofire")
