"""Regression and consistency checks for the paired sensor replay."""

from dataclasses import replace
from math import isfinite

import numpy as np
import pytest
from numpy.testing import assert_allclose

from qualification import fusion


def test_replay_and_gating() -> None:
    first = fusion.compare(trials=1, seed=47)
    second = fusion.compare(trials=1, seed=47)
    assert len(first.results) == 10
    for row, repeated in zip(first.results, second.results, strict=True):
        assert replace(row, median_replay_ms=0) == replace(repeated, median_replay_ms=0)
        assert row.nees.expected == 15
        assert row.gps_nis.expected == row.star_nis.expected == 3
        assert all(
            isfinite(s.mean) and s.mean >= 0
            for s in (row.nees, row.gps_nis, row.star_nis)
        )
        assert row.outliers_rejected == int(row.faults)
        assert row.position_rms_sigma_m > 0
    for faults in (False, True):
        rows = {r.method: r for r in first.results if r.faults == faults}
        assert set(rows) == {"ekf", "ckf", "ukf", "hybrid", "imm"}
        # The conditional map is exactly affine at fixed attitude and gyro bias.
        assert_allclose(
            rows["hybrid"].position_rmse_m, rows["ckf"].position_rmse_m, rtol=0.01
        )


def test_schedule_and_local_linear_map() -> None:
    history = fusion._generate(np.random.SeedSequence(51))
    assert sum(e.gps is not None for e in history.epochs) == 4
    assert sum(e.stars is not None for e in history.epochs) == 10
    model = fusion._Inertial()
    prior = history.initial
    control = history.epochs[0].control
    directions = np.eye(15)[:, model.partition(prior.point).linear]
    center = model.propagate(prior.point, control, 0.1)
    actual = model.linear_response(prior.point, control, 0.1, center, directions)
    reference = np.column_stack(
        [
            prior.space.minus(
                model.propagate(prior.space.plus(prior.point, d), control, 0.1), center
            )
            for d in directions.T
        ]
    )
    assert_allclose(actual, reference, atol=1e-14)
    with pytest.raises(ValueError):
        fusion.compare(trials=0)


def test_stress_histories_are_paired() -> None:
    def history(case: fusion.Scenario) -> fusion._Replay:
        return fusion._generate(np.random.SeedSequence(47), case)

    tight = history(fusion.Scenario.OVERCONFIDENT)
    wide = history(fusion.Scenario.WIDE)
    aligned = history(fusion.Scenario.ALIGNED)
    scale = history(fusion.Scenario.SCALE)
    assert_allclose(tight.initial.point.attitude, wide.initial.point.attitude)
    assert_allclose(
        [
            tight.initial.factor[6, 6],
            wide.initial.factor[6, 6],
            aligned.initial.factor[6, 6],
        ],
        [0.02, 0.35, 0.005],
    )
    for a, b, c, d in zip(
        tight.epochs, wide.epochs, aligned.epochs, scale.epochs, strict=True
    ):
        assert a.control == b.control == c.control
        assert_allclose(d.control.force.accel, np.array(a.control.force.accel) * 1.05)
        assert d.control.gyro == a.control.gyro
        if a.stars is not None:
            assert c.stars is not None
            assert_allclose(a.stars.attitude, c.stars.attitude)
        if a.gps is not None:
            assert b.gps is not None
            assert_allclose(a.gps.position, b.gps.position)
    gap = history(fusion.Scenario.OUTAGE)
    assert len(gap.epochs) == 60
    assert [i for i in range(1, 61) if gap.case.missing(i)] == list(range(6, 46))
    end = history(fusion.Scenario.MANEUVER).epochs[-1].truth
    assert_allclose(end.position, [5.5, -1.0, 1.75], atol=1e-12)
    assert_allclose(end.velocity, [0.0, 0.0, 1.0], atol=1e-12)


def test_stress_observability_and_conditioning() -> None:
    report = fusion.compare(trials=1, seed=47, stress=True)
    assert len(report.results) == 35
    for row in report.results:
        assert isfinite(row.worst_condition)
        assert isfinite(row.nees.mean)
        assert row.outliers_rejected == 0
        assert (row.outage_end_rmse_m is not None) == (
            row.scenario is fusion.Scenario.OUTAGE
        )
        if row.scenario is fusion.Scenario.THIN:
            assert_allclose(row.worst_condition, 1e14, rtol=1e-8)
        if row.scenario is fusion.Scenario.OVERCONFIDENT:
            assert row.no_tracker_trials == 1
            assert row.attitude_rmse_rad > 0.5
        if row.scenario is fusion.Scenario.ALIGNED:
            assert row.no_tracker_trials == 0
            assert row.attitude_rmse_rad < 0.05
