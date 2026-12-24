"""Paired motion benchmark and independent consistency checks."""

from dataclasses import replace
from typing import get_args

import numpy as np
import pytest
from numpy.random import default_rng
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from qualification import _imu_study as study
from qualification.motion_comparison import Model, Trajectory, _score, compare


def test_joint_innovation_and_marginal_nees() -> None:
    # Two correlated axes, with an extra parameter correlated to position.
    p = np.eye(16)
    p[0, 3] = p[3, 0] = 0.5
    p[0, 15] = p[15, 0] = 0.4
    state = replace(
        study.navigation_initial(default_rng(0)),
        position=(0.0, 0.0, 0.0),
        velocity=(0.0, 0.0, 0.0),
        attitude=(1.0, 0.0, 0.0, 0.0),
        parameters={"drag": 0.01},
        covariance=p,
    )
    delta = np.array([1.0, 0.0, 0.0, -1.0, 0.0, 0.0])
    sample = _score(state, delta, Rotation.from_rotvec([0.0, 0.2, 0.0]), delta)
    assert_allclose(sample.nees, 4 + 0.2**2)
    a = 1 + study.POSITION_STD**2
    b = 1 + study.VELOCITY_STD**2
    assert_allclose(sample.nis, (a + b + 1) / (a * b - 0.25))


def test_paired_replay_and_mismatch() -> None:
    report = compare(trials=3, seed=42)
    assert report == compare(trials=3, seed=42)
    assert len(report.results) == len(get_args(Trajectory.__value__)) * len(
        get_args(Model.__value__)
    )
    for trajectory in get_args(Trajectory.__value__):
        rows = {
            row.model: row for row in report.results if row.trajectory == trajectory
        }
        assert set(rows) == set(get_args(Model.__value__))
        # Independent translation blocks leave attitude driven by the shared gyro.
        assert (
            len({row.attitude_rmse_rad for name, row in rows.items() if name != "IMU"})
            == 1
        )
        for row in rows.values():
            assert row.nees.expected == 9 and row.nis.expected == 6
            assert 0 < row.predicted_position_rms_m < 1
        if trajectory == "drag":
            assert rows["PV"].position_rmse_m > 10 * rows["drag"].position_rmse_m
            assert rows["PV"].nis.mean > 100 * rows["drag"].nis.mean


def test_reject_empty_trial_or_outage() -> None:
    with pytest.raises(ValueError):
        compare(trials=0)
    with pytest.raises(ValueError):
        compare(outage_seconds=0)
