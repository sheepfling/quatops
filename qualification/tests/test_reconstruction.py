"""Check independent vector acquisition, loss of aiding and coupled motion."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from qualification import _imu_study as imu
from qualification import coupled_stress as coupled
from qualification import vector_stress as vectors
from quatops.python import hamilton


def test_body_to_world_from_two_references() -> None:
    truth = Rotation.from_rotvec([0.7, -1.2, 2.3])
    refs = imu.References(
        force=truth.inv().apply(imu.UP), field=truth.inv().apply(imu.FIELD)
    )
    estimate = Rotation.from_quat(hamilton.to_xyzw(refs.align()))
    np.testing.assert_allclose(estimate.as_matrix(), truth.as_matrix(), atol=1e-12)
    with pytest.raises(ValueError):
        imu.References(force=imu.UP, field=imu.UP).align()


@pytest.mark.parametrize(
    "case", [vectors.Case.ACCEL, vectors.Case.MAGNETIC, vectors.Case.BOTH]
)
def test_contaminated_vectors(case: vectors.Case) -> None:
    naive = vectors.run(case, protected=False, trials=3)
    guarded = vectors.run(case, protected=True, trials=3)
    assert naive.initial_deg == guarded.initial_deg
    assert naive.disturbance_end_deg > 10
    assert guarded.disturbance_end_deg < 5
    assert guarded.terminal_deg < 1 and guarded.recovered == 3


def test_coherent_false_heading_and_restoration() -> None:
    naive = vectors.run(vectors.Case.FALSE_TRACKER, protected=False, trials=3)
    guarded = vectors.run(vectors.Case.FALSE_TRACKER, protected=True, trials=3)
    assert naive.false_fixes_used == guarded.true_fixes_used == 150
    assert guarded.false_fixes_used == 0
    assert guarded.recovered == 3 and naive.recovered == 0


def test_vector_reacquisition_after_drift() -> None:
    baseline = vectors.run(vectors.Case.DRIFT, protected=False, trials=2)
    guarded = vectors.run(vectors.Case.DRIFT, protected=True, trials=2)
    assert guarded.disturbance_end_deg == baseline.disturbance_end_deg > 10
    assert guarded.resets == guarded.recovered == 2
    assert guarded.terminal_deg < 1


def test_rotation_error_reaches_world_acceleration() -> None:
    clean = coupled.run(coupled.Case.CLEAN, trials=3)
    gap = coupled.run(coupled.Case.GPS_GAP, trials=3)
    unchecked = coupled.run(coupled.Case.UNCHECKED, trials=3)
    gated = coupled.run(coupled.Case.GATED, trials=3)
    assert unchecked.false_used == gated.clean_after_used == 60
    assert gated.false_used == 0
    assert unchecked.attitude_deg > 20 and unchecked.acceleration_m_s2 > 1
    assert unchecked.acceleration_true_attitude_m_s2 < unchecked.acceleration_m_s2
    for row in (clean, gap, gated):
        assert row.attitude_deg < 1 and row.acceleration_m_s2 < 0.25
        assert row.velocity_m_s < 0.5 and row.position_m < 1


@pytest.mark.parametrize("profile", ["sbg_pulse_40", "ADIS16470"])
def test_profile_channel_scales_and_seeded_replay(profile: str) -> None:
    # ADIS16470 exposed the pre-0.1.4 full-scale normalization error.
    # The two SBG outputs use different counts per SI unit.
    row = coupled.run(coupled.Case.GATED, profile=profile, trials=1)
    assert row == coupled.run(
        coupled.Case.GATED, profile=f"hardware_estimates/{profile}.yaml", trials=1
    )
    assert row.profile and row.profile.endswith(f"{profile}.yaml")
    assert row.imu_hz == 20 and row.nominal_period_s == 0.0005
    assert row.attitude_deg < 1 and row.acceleration_m_s2 < 0.3
    assert row.false_used == 0 and row.clean_after_used == 20


def test_nominal_rate_preserves_aiding_schedule() -> None:
    row = coupled.run(
        coupled.Case.UNCHECKED, profile="ideal", native_rate=True, trials=1
    )
    assert row.imu_hz == 100
    assert row.false_used == row.clean_after_used == 20
    with pytest.raises(ValueError, match="requires a profile"):
        coupled.run(coupled.Case.CLEAN, native_rate=True)
