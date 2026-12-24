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
