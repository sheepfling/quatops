"""Checks for the opt-in, independently clocked qualification experiments."""

from dataclasses import replace

import numpy as np
import pytest
from numpy.testing import assert_allclose

from experiments import mekf_qualification as suite
from experiments.attitude_mekf import State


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
