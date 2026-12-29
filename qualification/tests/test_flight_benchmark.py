"""Check paired sensor loss, uncertainty and benchmark output on a short capture."""

from dataclasses import replace
from itertools import islice
from json import loads
from pathlib import Path

import numpy as np
import pytest

from qualification import flight_benchmark as bench
from qualification import friendship_imu as imu
from qualification import rotation_flight as study
from qualification._preintegration import statistics
from qualification.friendship import Phase


def test_paired_flight(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    mission = imu.Mission(
        powered=True, profile="ICM-42688-P", hz=2, star_min_altitude_m=100.0
    )
    samples = list(islice(imu.samples(mission), 96))
    # Compress event labels only, preserving the actual generated IMU samples.
    for i in range(40, len(samples)):
        samples[i] = replace(samples[i], phase=Phase.ENTRY if i < 64 else Phase.CHUTE)
    monkeypatch.setattr(imu, "samples", lambda _: iter(samples))
    study.capture(tmp_path / "sensors.npz", mission, coupled=True)
    stream = tmp_path / "sensors.npz"
    tmp_path = tmp_path / "calibrated"
    study.compare(tmp_path, stream, correct_gain=True)
    assert stream.read_bytes() == (tmp_path / "sensors.npz").read_bytes()
    w = bench._windows(tmp_path)[0]
    np.testing.assert_allclose(w.gyro[0], samples[0].gyro / 1.005)
    np.testing.assert_allclose(w.force[0], samples[0].force / 1.005)
    np.testing.assert_allclose(
        w.prior.covariance[9:, 9:],
        statistics(mission.profile, 0.5).initial_bias / 1.005**2,
    )
    # Poison all withheld samples. Neither held controls nor latent dynamics may read them.
    gyro = w.gyro.copy()
    gyro[w.outage] = np.nan
    for m in bench._METHODS:
        if m.name in ("ekf", "constant-rate", "angular-acceleration", "rigid-body"):
            clean = bench._run(w, m, dropout=True)
            poisoned = bench._run(replace(w, gyro=gyro), m, dropout=True)
            assert clean.event_angle_deg == poisoned.event_angle_deg
    bench.compare([tmp_path], tmp_path)
    results = loads((tmp_path / "benchmark.json").read_text())
    assert len(results["cases"]) == 6
    for case in results["cases"]:
        scores = {s["method"]: s for s in case["scores"]}
        assert len(scores) == 13
        assert all(row["min_correlation_eigenvalue"] > 0 for row in scores.values())
        for rule in ("ekf", "ckf", "ukf", "hybrid"):
            assert scores[rule]["attitude_deg"] == pytest.approx(
                scores[rule + " root"]["attitude_deg"], abs=1e-6
            )
    assert (tmp_path / "benchmark.pdf").read_bytes().startswith(b"%PDF")
