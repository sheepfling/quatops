"""Check integrated angular competition, shared priors, fault isolation and sensitivity."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from matplotlib.backends.backend_pdf import PdfPages

from qualification import flight_faults as faults
from qualification import flight_review, joint_imm, navigation_checks
from qualification import rotation_flight as study
from qualification.flight_benchmark import _Window
from qualification.friendship_imu import Mission, _initial_state
from qualification.launch_alignment import _aligned
from quatops_estimation import filtering


def test_angular_pairs(tmp_path: Path) -> None:
    mission = Mission(powered=True, hz=10)
    stream = tmp_path / "sensors.npz"
    study.capture(stream, mission, coupled=True, until_s=2.0)
    study._fly(
        study._Trial(
            directory=tmp_path,
            predictor=study.Predictor.GYRO,
            acceleration_density=1e-5,
            jerk_density=1e-4,
        )
    )
    path = tmp_path / f"{mission.seed}.npz"
    joint_imm.run(tmp_path, path)
    with np.load(path, allow_pickle=False) as d:
        assert d["probability"].shape == (20, 3)
        np.testing.assert_allclose(d["probability"].sum(axis=1), 1.0)
        assert d["probability"][-1, 0] > 0.5
        np.linalg.cholesky(d["covariance"])
    with PdfPages(tmp_path / "review.pdf") as pdf:
        metrics = flight_review._compare(tmp_path, tmp_path, pdf)
        assert pdf.get_pagecount() == 1
    assert [row.method for row in metrics] == ["Joint IMM", "Gyro control"]
    assert all(np.isfinite(row.attitude_nees) for row in metrics)
    # The angular coordinates are held by translation. Preserve the entire
    # correlated position/velocity block and add no angular noise here.
    model = study._Strapdown(
        accel=(1.0, 0.0, 0.0), gravity=(0.0, 0.0, 0.0), accel_std=2.0
    )
    nav = _initial_state(41)
    full = model(joint_imm._enter(nav), 0.1)
    assert full.noise is not None
    expected = model(nav, 0.1).noise
    assert expected is not None
    np.testing.assert_allclose(full.noise[:6, :6], expected)
    assert not full.noise[6:].any()


def test_sensitivity_and_faults() -> None:
    base = _initial_state(41)
    aligned = _aligned(base, 41)
    assert np.trace(aligned.covariance[6:9, 6:9]) < np.trace(base.covariance[6:9, 6:9])
    n = 100
    t = np.arange(1, n + 1) / 10
    gps = np.full((n, 6), np.nan)
    gps[9::10] = 0
    star = np.full((n, 4), np.nan)
    star[19::20] = (1.0, 0.0, 0.0, 0.0)
    w = _Window(
        name="fixture",
        profile="hg1700ag58",
        seed=41,
        corrected=False,
        prior=base,
        time=t,
        dt=np.full(n, 0.1),
        gyro=np.tile(t[:, None], (1, 3)),
        force=np.full((n, 3), 10.0),
        gps=gps,
        star=star,
        attitude=np.tile(base.attitude, (n, 1)),
        pv=np.zeros((n, 6)),
        outage=(t >= 2) & (t < 5),
        scale=np.ones(6),
    )
    for fault in faults._Fault:
        sample = faults._inject(w, fault, 5.0)
        assert any(
            not np.array_equal(a, b, equal_nan=True)
            for a, b in (
                (sample.force, w.force),
                (sample.dt, w.dt),
                (sample.gps, w.gps),
                (sample.gyro, w.gyro),
                (sample.star, w.star),
            )
        )
    assert np.isfinite(w.gyro).all()
    assert np.isfinite(w.gps[:, 0]).sum() == 10
    spec = navigation_checks._spectrum(replace(w, star=np.full_like(w.star, np.nan)))
    assert not any(spec["tracker"])
    np.testing.assert_allclose(spec["both"], spec["GPS"])
    state = replace(base, position=(0.0, 0.0, 0.0), covariance=np.eye(15))
    for variance in (
        navigation_checks._precise(state),
        navigation_checks._precise(filtering.RootState.from_state(state)),
    ):
        assert variance == pytest.approx(1 / (1 + 250 / 1e-10), abs=1e-22)
