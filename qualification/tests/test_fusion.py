"""Regression and consistency checks for the paired sensor replay."""

from dataclasses import replace
from math import isfinite

import numpy as np
import pytest
from numpy.testing import assert_allclose

from qualification import fusion
from quatops_estimation.eskf import Nominal
from quatops_estimation.inference import Estimate
from quatops_estimation.verification import verify_process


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


def test_trace_reproduces_selected_child_and_imm_gates() -> None:
    report = fusion.compare(
        seed=47,
        trials=1,
        first_trial=7,
        trace=True,
        scenarios=[fusion.Scenario.FAULT],
        methods=["imm"],
    )
    (row,) = report.results
    assert report.first_trial == 7
    assert row.trace is not None and len(row.trace) == 20
    assert sum(e.outage for e in row.trace) == 7
    spike = row.trace[14]
    assert [d.mode for d in spike.decisions] == ["nominal", "rough"]
    assert all(
        d.sensor == "gps" and not d.accepted and d.prior == d.posterior
        for d in spike.decisions
    )
    assert [d.sensor for d in row.trace[-1].decisions] == [
        "gps",
        "gps",
        "stars",
        "stars",
    ]
    assert_allclose(row.trace[-1].position_error_m, row.position_rmse_m)
    expected = fusion._run(
        fusion._generate(np.random.SeedSequence(47).spawn(8)[7], fusion.Scenario.FAULT),
        "imm",
    )
    assert_allclose(row.nees.mean, expected.nees)
    assert_allclose(row.position_rmse_m**2, expected.position2)


def test_worst_trial_replays_and_methods_are_paired() -> None:
    case = fusion.Scenario.WIDE
    report = fusion.compare(
        trials=4, first_trial=5, scenarios=[case], methods=["ekf", "hybrid"]
    )
    assert [r.method for r in report.results] == ["ekf", "hybrid"]
    for row in report.results:
        worst = row.worst_position
        assert worst is not None and 5 <= worst.trial < 9
        replay = fusion.compare(
            trials=1, first_trial=worst.trial, methods=[row.method], scenarios=[case]
        )
        assert worst.error_m == replay.results[0].position_rmse_m
        assert worst.error_m >= row.position_rmse_m


def test_replay_error_includes_command(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(estimate: Estimate[Nominal]) -> float:
        raise FloatingPointError("test failure")

    monkeypatch.setattr(fusion, "_condition", fail)
    with pytest.raises(FloatingPointError) as error:
        fusion.compare(
            trials=1,
            seed=123,
            first_trial=17,
            methods=["ckf"],
            scenarios=[fusion.Scenario.THIN],
        )
    assert error.value.__notes__ == [
        "python3.12 -m scripts.ci fusion --seed 123 --trial 17 --scenario thin --method ckf --table"
    ]


def test_invalid_replay_requests() -> None:
    with pytest.raises(ValueError, match="single trial"):
        fusion.compare(trials=2, trace=True)
    with pytest.raises(ValueError, match="nonnegative"):
        fusion.compare(first_trial=-1)
    with pytest.raises(ValueError, match="distinct"):
        fusion.compare(methods=["ekf", "ekf"])
    with pytest.raises(ValueError, match="scenarios"):
        fusion.compare(stress=True, scenarios=[fusion.Scenario.CLEAN])


def test_inertial_model_contract() -> None:
    history = fusion._generate(np.random.SeedSequence(47))
    model = fusion._Inertial()
    verify_process(
        history.initial,
        model=model,
        control=history.epochs[0].control,
        dt=0.1,
        noise=model.noise,
        algorithm="hybrid",
    ).assert_valid()
