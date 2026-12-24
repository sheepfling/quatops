"""Checks for the opt-in, independently clocked qualification trials."""

import json
import sys
from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from qualification import mekf_qualification as suite
from quatops_estimation.mekf import State


def test_gyro_sweep_keeps_aiding_inputs_fixed(monkeypatch: pytest.MonkeyPatch) -> None:
    samples: list[np.ndarray] = []
    update = suite._Innovations.update

    def record(
        self: suite._Innovations,
        state: State,
        world: np.ndarray,
        body: np.ndarray,
        std: float,
    ) -> State:
        samples.append(np.concatenate((world, body, [std])))
        return update(self, state, world, body, std)

    monkeypatch.setattr(suite._Innovations, "update", record)
    case = suite.Scenario(gyro_hz=10, seconds=3, motion="tumbling")
    slow = suite.qualify(case, trials=1)
    fast = suite.qualify(replace(case, gyro_hz=100), trials=1)
    assert slow.accel_updates == fast.accel_updates == 30
    assert slow.field_updates == fast.field_updates == 15
    assert len(samples) == 90
    assert_allclose(samples[:45], samples[45:], atol=1e-14, rtol=0)


def test_stationary_gap_grows_heading_uncertainty_and_recovers() -> None:
    case = suite.Scenario(motion="stationary", field_gap=True)
    gap = suite.qualify(case, trials=2)
    normal = suite.qualify(replace(case, field_gap=False), trials=2)
    assert gap.field_updates == 20
    assert normal.field_updates == 30
    assert gap.first_third == normal.first_third
    assert (
        gap.second_third.heading_rad > gap.first_third.heading_rad > gap.end.heading_rad
    )
    assert gap.second_third.gyro_bias_rad_s > normal.second_third.gyro_bias_rad_s
    assert gap.end.gyro_bias_rad_s < gap.second_third.gyro_bias_rad_s


def test_lag_does_not_bridge_outages() -> None:
    case = suite.Scenario(seconds=3, gyro_hz=10, field_hz=1, field_gap=True)
    result = suite.qualify(case, trials=2)
    assert result.field_updates == 2
    assert result.field_lag_one is None
    assert result.accel_updates == 30
    assert result == suite.qualify(case, trials=2)


def test_whitened_innovation_score_and_lag() -> None:
    tracker = suite._Innovations()
    state = State((1, 0, 0, 0), (0, 0, 0), np.zeros((6, 6)))
    world = np.array([0.0, 0.0, 1.0])
    tracker.update(state, world, world + [2.0, 0.0, 0.0], 2.0)
    assert tracker.lag is None
    tracker.update(state, world, world + [-4.0, 2.0, 0.0], 2.0)
    assert tracker.nis == pytest.approx(5.0)
    assert tracker.lag == pytest.approx(-2 / 3)


def test_scenario_rejects_unaligned_or_ambiguous_inputs() -> None:
    with pytest.raises(ValueError, match="divide"):
        suite.Scenario(gyro_hz=50, field_hz=7)
    with pytest.raises(ValueError, match="scale"):
        suite.Scenario(noise_scale=float("nan"))
    with pytest.raises(ValueError, match="multiple"):
        suite.Scenario(seconds=5)
    with pytest.raises(ValueError, match="aliasing"):
        suite.Scenario(gyro_hz=1, accel_hz=1, field_hz=1, motion="aggressive")
    with pytest.raises(ValueError, match="trials"):
        suite.qualify(suite.Scenario(), trials=0)


@pytest.mark.parametrize("field_gap", [False, True])
def test_accel_outage_and_reacquisition(field_gap: bool) -> None:
    case = suite.Scenario(accel_gap=True, field_gap=field_gap)
    gap = suite.qualify(case, trials=2)
    continuous = suite.qualify(suite.Scenario(), trials=2)
    assert gap.accel_updates == 40
    assert gap.field_updates == (20 if field_gap else 30)
    assert gap.first_third == continuous.first_third
    assert gap.second_third.heading_rad > continuous.second_third.heading_rad
    assert gap.end.heading_rad < gap.second_third.heading_rad
    assert gap.end.gyro_bias_rad_s < gap.second_third.gyro_bias_rad_s


def test_sparse_accel_gap_has_no_adjacent_samples() -> None:
    case = suite.Scenario(seconds=3, accel_hz=1, accel_gap=True)
    report = suite.qualify(case, trials=1)
    assert report.accel_updates == 2
    assert report.accel_lag_one is None
    assert report.field_lag_one is not None


def test_seeded_consistency_and_both_rejection_tails() -> None:
    report = suite.qualify(suite.Scenario(gyro_hz=10), seed=2027, trials=50)
    checks = suite.assess({"low_rate": report})
    assert len(checks) == 3
    assert all(check.passed for check in checks)
    biased = replace(
        report,
        nees=replace(report.nees, mean=0.1),
        field_nis=replace(report.field_nis, mean=30.0),
    )
    checks = suite.assess({"normal": report, "biased": biased})
    assert all(check.threshold == pytest.approx(0.05 / 6) for check in checks)
    assert {(c.case, c.metric) for c in checks if not c.passed} == {
        ("biased", "nees"),
        ("biased", "field_nis"),
    }
    with pytest.raises(ValueError, match="at least one"):
        suite.assess({})


def test_check_reports_failure_before_exiting(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Inject a large NEES to exercise the overconfidence diagnostic.
    report = suite.qualify(suite.Scenario(seconds=3, gyro_hz=10), trials=2)
    biased = replace(report, nees=replace(report.nees, mean=1000.0))
    monkeypatch.setattr(suite, "qualify", lambda *args, **kwargs: biased)
    monkeypatch.setattr(sys, "argv", ["study", "--case", "low_rate", "--check"])
    with pytest.raises(SystemExit) as exit_status:
        suite._main()
    assert exit_status.value.code == 1
    data = json.loads(capsys.readouterr().out)
    assert not data["passed"]
    assert data["reports"]["low_rate"]["nees"]["mean"] == 1000.0
    assert any(c["metric"] == "nees" and not c["passed"] for c in data["checks"])
