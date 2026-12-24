"""Regression for the paired quaternion ensemble."""

from qualification.attitude_ensemble import run


def test_paired_tracker_noise_calibration() -> None:
    for calibrated, optimistic in zip(run(), run(optimistic=True), strict=True):
        assert calibrated.minimum_observable_rank == 3
        assert calibrated.nees is not None and optimistic.nees is not None
        for metric in (calibrated.nees, *calibrated.nis):
            assert metric.lower < metric.mean < metric.upper
        for metric in (optimistic.nees, *optimistic.nis):
            assert metric.mean > metric.upper
