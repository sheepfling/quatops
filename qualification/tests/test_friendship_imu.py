"""Verify the continuous orbital IMU and independent navigation replay."""

from math import isclose

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from qualification.friendship import Conditions, Phase
from qualification.friendship_imu import Mission, run, samples


def test_ideal_orbital_imu() -> None:
    previous = Rotation.identity()
    seconds = 0.0
    seen: list[Phase] = []
    cross_track = 0.0
    peak = np.zeros(3)
    for sample in samples(Mission(hz=2, profile="ideal")):
        if not seen or sample.phase != seen[-1]:
            seen.append(sample.phase)
        assert 0 < sample.dt <= 0.5
        assert isclose(sample.seconds - seconds, sample.dt, abs_tol=1e-9)
        seconds = sample.seconds
        # Body increments belong to the interval's starting axes.
        predicted = previous * Rotation.from_rotvec(sample.gyro * sample.dt)
        assert (predicted.inv() * sample.attitude).magnitude() < 1e-9
        assert np.linalg.norm(sample.gyro) < 1
        peak = np.maximum(peak, np.abs(sample.gyro))
        cross_track = max(cross_track, abs(sample.position[2]))
        if sample.phase is Phase.COAST:
            assert np.linalg.norm(sample.force) == 0
            assert 9 < np.linalg.norm(sample.acceleration) < 10
        elif sample.phase is Phase.RETRO:
            assert -3.5 < sample.force[1] < -3.3
            assert abs(sample.force[0]) < 0.001
        previous = sample.attitude
    assert seen == list(Phase)
    assert np.all(peak > 0.1)
    assert cross_track == pytest.approx(500.0)
    assert seconds == pytest.approx(7272.41, abs=0.1)


def test_one_orbit_joint_reconstruction() -> None:
    scores = run(Mission(hz=2, star_min_altitude_m=0.0))
    assert [s.phase for s in scores] == list(Phase)
    assert scores[-1].altitude_m == pytest.approx(0.0, abs=1e-5)
    assert sum(s.fixes for s in scores) == int(scores[-1].end_s) - 60
    assert sum(s.stars for s in scores) == int(scores[-1].end_s / 2) - 15
    for s in scores:
        assert s.attitude_deg < 1
        assert s.acceleration_m_s2 < 0.3
        assert s.position_m < 5
        assert s.velocity_m_s < 0.5


def test_mission_bounds() -> None:
    with pytest.raises(ValueError, match="orbits"):
        Conditions(orbits=0)
    with pytest.raises(ValueError, match="Hz"):
        Mission(hz=0)
