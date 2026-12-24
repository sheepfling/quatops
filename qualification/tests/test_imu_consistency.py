"""Opt-in integration and reference tests for the IMU consistency study."""

import itertools
import json
import os
import subprocess
import sys
from importlib.util import find_spec

import numpy as np
import pytest
from imu_error_model import AxisConfig, ImuConfig, ImuModel
from numpy.testing import assert_allclose
from scipy.spatial.transform import Rotation

from qualification import _imu_study
from qualification import imu_consistency as study
from quatops_estimation.ensemble import summary
from quatops_estimation.mekf import Propagation


def test_initial_sample_and_rotating_interval_use_start_axes() -> None:
    model = ImuModel(ImuConfig(), rng=np.random.default_rng(3))
    start = Rotation.from_euler("x", 90, degrees=True)
    end = start * Rotation.from_rotvec([0.0, 0.0, 0.1])
    baseline = model.measure(2.0, np.zeros(3), start.as_matrix())
    assert baseline.dt == 0.0
    assert_allclose(baseline.delta_theta, 0.0)
    assert_allclose(baseline.delta_v, 0.0)
    sample = model.measure(2.25, np.array([0.0, 0.0, 2.0]), end.as_matrix())
    assert sample.dt == 0.25
    assert_allclose(sample.angular_rate, [0.0, 0.0, 0.4], atol=1e-12)
    assert_allclose(sample.acceleration, [0.0, 8.0, 0.0], atol=1e-12)


def test_checkpoint_bias_includes_the_walk_used_in_this_interval() -> None:
    config = ImuConfig(gyroscope=AxisConfig(turn_on_bias_std=0.02, bias_std=0.003))
    model = ImuModel(config, rng=np.random.default_rng(13))
    model.measure(0.0, np.zeros(3), np.eye(3))
    sample = model.measure(0.1, np.zeros(3), np.eye(3))
    checkpoint = model.snapshot()
    assert np.linalg.norm(checkpoint.gyroscope_bias) > 0
    assert_allclose(
        sample.angular_rate,
        np.asarray(checkpoint.gyroscope_turn_on_bias) + checkpoint.gyroscope_bias,
    )


def test_finer_prediction_converges_to_continuous_reference() -> None:
    results = study.compare_covariance()
    assert [entry.dt for entry in results] == [0.1, 0.02, 0.01, 0.005]
    assert all(
        0 < b.relative_error < a.relative_error for a, b in itertools.pairwise(results)
    )
    assert results[-1].relative_error < 0.0004


def test_scores_use_covariance_and_independent_trial_count() -> None:
    assert _imu_study.score(np.array([2.0, 3.0]), np.diag([4.0, 9.0])) == pytest.approx(
        2.0
    )
    interval = summary([3.0] * 100, 3)
    assert interval.mean == interval.expected == 3
    assert interval.lower == pytest.approx(2.539123)
    assert interval.upper == pytest.approx(3.498745)


def test_seed_replay_and_ensemble_scale() -> None:
    report = study.run(seed=100, trials=32, steps=25)
    assert report == study.run(seed=100, trials=32, steps=25)
    assert report.nees != study.run(seed=101, trials=32, steps=25).nees
    # Smoke checks only. A correct filter can miss a 95% interval.
    assert 2 < report.nees.mean < 12
    assert 1 < report.accel_nis.mean < 7
    assert 0 < report.attitude_rmse_rad < 0.02
    assert 0 < report.bias_rmse_rad_s < 0.03


def test_reject_empty_ensembles() -> None:
    with pytest.raises(ValueError):
        study.run(trials=0)
    with pytest.raises(ValueError):
        study.run(steps=0)


@pytest.mark.parametrize("method", ["van_loan", "closed_form"])
def test_repeated_steps_match_one_frozen_step(method: Propagation) -> None:
    for result in study.compare_covariance(method=method):
        assert result.relative_error < 1e-12


def test_paired_replay_with_jitter_and_fast_turns() -> None:
    sola = study.run(seed=83, trials=4, steps=15, dt=0.1, jitter=0.3, rate_scale=10)
    exact = study.run(
        seed=83,
        trials=4,
        steps=15,
        dt=0.1,
        jitter=0.3,
        rate_scale=10,
        method="van_loan",
    )
    closed = study.run(
        seed=83,
        trials=4,
        steps=15,
        dt=0.1,
        jitter=0.3,
        rate_scale=10,
        method="closed_form",
    )
    assert_allclose(
        [
            closed.nees.mean,
            closed.accel_nis.mean,
            closed.attitude_rmse_rad,
            closed.bias_rmse_rad_s,
        ],
        [
            exact.nees.mean,
            exact.accel_nis.mean,
            exact.attitude_rmse_rad,
            exact.bias_rmse_rad_s,
        ],
        rtol=1e-11,
    )
    assert sola.method == "sola"
    assert exact.min_terminal_eigenvalue > 0 and sola.min_terminal_eigenvalue > 0
    assert exact.nees != sola.nees
    # The single-step accelerometer score is computed before either
    # predictor touches the covariance. Both must see the same initial IMU draw.
    first = study.run(seed=83, trials=4, steps=1, jitter=0.3)
    second = study.run(seed=83, trials=4, steps=1, jitter=0.3, method="van_loan")
    assert first.accel_nis == second.accel_nis
    assert first.attitude_rmse_rad == second.attitude_rmse_rad
    assert first.bias_rmse_rad_s == second.bias_rmse_rad_s


def test_invalid_sampling_scenarios() -> None:
    with pytest.raises(ValueError, match="jitter"):
        study.run(jitter=1.0)
    with pytest.raises(ValueError, match="positive"):
        study.run(dt=0)
    with pytest.raises(ValueError, match="below pi"):
        study.run(dt=1, rate_scale=10)


@pytest.mark.skipif(find_spec("numba") is None, reason="optional compiled predictor")
def test_compiled_replay_matches_closed_form() -> None:
    reference = study.run(
        seed=19, trials=6, steps=15, jitter=0.3, rate_scale=10, method="closed_form"
    )
    compiled = study.run(
        seed=19, trials=6, steps=15, jitter=0.3, rate_scale=10, method="numba"
    )
    assert_allclose(
        [
            compiled.nees.mean,
            compiled.accel_nis.mean,
            compiled.attitude_rmse_rad,
            compiled.bias_rmse_rad_s,
        ],
        [
            reference.nees.mean,
            reference.accel_nis.mean,
            reference.attitude_rmse_rad,
            reference.bias_rmse_rad_s,
        ],
        rtol=1e-11,
    )
    assert max(c.relative_error for c in compiled.covariance_comparison) < 1e-12


def test_default_comparison_keeps_numba_optional(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(
        sys, "argv", ["study", "--method", "all", "--trials", "1", "--steps", "1"]
    )
    monkeypatch.setitem(sys.modules, "numba", None)
    study._main()
    assert set(json.loads(capsys.readouterr().out)) == {
        "sola",
        "closed_form",
        "van_loan",
    }


@pytest.mark.skipif(find_spec("numba") is None, reason="optional compiled predictor")
def test_compiled_timing_requires_jit() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "qualification.imu_consistency",
            "--method",
            "numba",
            "--timing",
            "--trials",
            "1",
            "--steps",
            "1",
        ],
        env={**os.environ, "NUMBA_DISABLE_JIT": "1"},
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2
    assert "requires JIT compilation" in result.stderr
    assert not result.stdout
