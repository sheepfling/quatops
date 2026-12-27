"""Time weighting and trace integrity for the joint flight report."""

from pathlib import Path

import numpy as np
import pytest

from qualification.friendship import Phase
from qualification.navigation_scores import evaluate


def test_duration_weighted_scores_and_outages(tmp_path: Path) -> None:
    path = tmp_path / "flight.npz"
    phases = [*Phase, Phase.ENTRY]
    n = len(phases)
    error = np.zeros((n, 15))
    error[-1, 0] = 4.0
    trace = {
        "phase": np.array([p.value for p in phases]),
        "seconds": np.cumsum([1.0] * (n - 1) + [3.0]),
        "phase_seconds": np.full(n, 601.0),
        "prior": np.ones((n, 1)),
        "posterior": np.ones((n, 1)),
        "error": error,
        "covariance": np.tile(np.eye(15), (n, 1, 1)),
        "pv_nees": error[:, 0] ** 2,
        "joint_nees": error[:, 0] ** 2,
        "attitude_nees": np.zeros(n),
        "pv_white": np.full((n, 6), np.nan),
        "star_white": np.full((n, 3), np.nan),
        "acceleration": np.zeros((n, 3)),
        "imu_acceleration": np.zeros((n, 3)),
        "model_acceleration": np.zeros((n, 3)),
    }
    np.savez(path, allow_pickle=False, **trace)
    window = evaluate(path).entry_window
    assert window is not None and window.blocks == 2
    assert window.position_m == pytest.approx(np.sqrt(12))
    assert window.joint_nees == 12.0
    assert window.stars == window.fixes == 0
    assert window.star_nis is window.pv_nis is None
    assert window.interval_rate_rms_deg_s is None
    assert window.predicted_attitude_rms_deg == pytest.approx(np.rad2deg(np.sqrt(3)))
    trace["attitude_xyzw"] = np.tile([0.0, 0.0, 0.0, 1.0], (n, 1))
    trace["delta_rotation_wxyz"] = np.tile([1.0, 0.0, 0.0, 0.0], (n, 1))
    trace["delta_rotation_wxyz"][-1] = [np.cos(0.15), np.sin(0.15), 0.0, 0.0]
    np.savez(path, allow_pickle=False, **trace)
    measured = evaluate(path).entry_window
    assert measured is not None
    assert measured.interval_rate_rms_deg_s == pytest.approx(
        np.rad2deg(0.1) * np.sqrt(0.75)
    )
    trace["star_white"][-1] = [1.0, 1.0, 1.0]
    np.savez(path, allow_pickle=False, **trace)
    report = evaluate(path)
    assert report.before_first_star is not None and report.before_first_star.stars == 0
    assert (
        report.after_first_star is not None and report.after_first_star.star_nis == 3.0
    )
    trace["posterior"][0, 0] = 0.9
    np.savez(path, allow_pickle=False, **trace)
    with pytest.raises(ValueError, match="posterior"):
        evaluate(path)
