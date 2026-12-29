"""Guard against tracker lockout and accidental resets on isolated bad fixes."""

import pytest

from qualification.orientation_stress import Case, run
from quatops_estimation.mekf import Algorithm


@pytest.mark.parametrize("algorithm", ["ekf", "ckf", "ukf"])
def test_half_turn_recovery(algorithm: Algorithm) -> None:
    gated = run(degrees_initial=180, algorithm=algorithm, trials=2)
    assert gated.locked_out == 2 and gated.settled == 0
    full = run(degrees_initial=180, algorithm=algorithm, trials=2, realign=True)
    root = run(
        degrees_initial=180,
        algorithm=algorithm,
        trials=2,
        realign=True,
        square_root=True,
    )
    for row in (full, root):
        assert row.settled == row.resets == 2
        assert row.locked_out == 0
        assert row.attitude_rmse_deg < 1
        assert row.median_settle_s is not None and row.median_settle_s >= 1.6
    assert root.nees == pytest.approx(full.nees)
    assert root.nis == pytest.approx(full.nis)
    assert root.bias_rmse_rad_s == pytest.approx(full.bias_rmse_rad_s)


def test_clipping_during_tracker_loss() -> None:
    clean = run(degrees_initial=0, case=Case.OUTAGE, realign=True, trials=3)
    assert clean.resets == 0 and clean.settled == 3
    clipped = run(degrees_initial=0, case=Case.CLIPPED, trials=3)
    assert clipped.locked_out == 3
    recovered = run(degrees_initial=0, case=Case.CLIPPED, trials=3, realign=True)
    assert recovered.resets == recovered.settled == 3
    assert recovered.attitude_rmse_deg < 1


@pytest.mark.parametrize("angle", [-1, 181, float("nan")])
def test_invalid_angle(angle: float) -> None:
    with pytest.raises(ValueError):
        run(degrees_initial=angle)
