"""Coverage of paired environmental changes, switching and Davis work reduction."""

from collections.abc import Sequence
from dataclasses import replace
from math import isfinite

import numpy as np
import pytest
from numpy.testing import assert_allclose

from qualification import _imu_study as study
from qualification import aerospace_benchmark as bench
from qualification.aerospace_benchmark import Lane, Phase, compare
from quatops_estimation.aerodynamics import Aerodynamics
from quatops_estimation.eskf import Nominal, Translation
from quatops_estimation.inference import Rule


def test_continuous_coast_and_return() -> None:
    samples = bench._profile()
    boost = [s for s in samples if s.phase == Phase.BOOST]
    coast = [s for s in samples if s.phase == Phase.COAST]
    assert boost[0].scalar.density > boost[-1].scalar.density
    for i, sample in enumerate(coast, 1):
        assert sample.scalar.density == sample.vector.density == 0.0
        assert_allclose(
            sample.velocity,
            boost[-1].velocity + np.array([0.0, 0.0, -2.0]) * bench._DT * i,
            atol=1e-12,
            rtol=0.0,
        )


def test_paired_modes_and_replay() -> None:
    results = compare(trials=1)
    assert len(results) == 4 * len(Lane) * len(Phase)
    for row in results:
        assert (row.terminal_nis is None) == (row.phase == Phase.COAST)
        assert (row.cvac_probability is None) == (row.lane != Lane.IMM)
        assert row.median_ms > 0
        assert (
            isfinite(row.peak_velocity_condition) and row.peak_velocity_condition >= 1
        )
        if row.lane == Lane.IMM and row.phase in (Phase.ENTRY, Phase.RECOVERY):
            assert row.cvac_probability is not None
            if row.phase == Phase.ENTRY:
                assert row.cvac_probability > 0.9
            else:
                assert row.cvac_probability < 0.1
            assert all(
                row.prior_rmse_m_s < other.prior_rmse_m_s
                for other in results
                if other.algorithm == row.algorithm
                and other.phase == row.phase
                and other.lane != Lane.IMM
            )

    def errors(rule: Rule, lane: Lane) -> list[float]:
        return [
            r.prior_rmse_m_s for r in results if r.algorithm == rule and r.lane == lane
        ]

    for lane in Lane:
        assert_allclose(
            errors("hybrid", lane), errors("ckf", lane), atol=1e-4, rtol=0.0
        )
    retry = compare(trials=1, algorithms=["ekf"])
    assert [replace(r, median_ms=0) for r in retry] == [
        replace(r, median_ms=0) for r in results if r.algorithm == "ekf"
    ]
    with pytest.raises(ValueError):
        compare(trials=0)


@pytest.mark.parametrize(
    "algorithm,expected", [("ckf", [32, 36]), ("ukf", [32, 36]), ("hybrid", [8, 12])]
)
def test_actual_cloud_sizes(
    monkeypatch: pytest.MonkeyPatch, algorithm: Rule, expected: list[int]
) -> None:
    sizes: list[int] = []
    propagate = Aerodynamics.propagate_many

    def record(
        self: Aerodynamics, states: Sequence[Nominal], dt: float
    ) -> list[Translation]:
        sizes.append(len(states))
        return propagate(self, states, dt)

    monkeypatch.setattr(Aerodynamics, "propagate_many", record)
    nav = study.navigation_initial(np.random.default_rng(8), velocity=bench._INITIAL)
    bank = bench._start(nav, bench._profile()[0], Lane.IMM, algorithm)
    bank.predict(
        transition=bench._SWITCH,
        dt=bench._DT,
        gyro=(0, 0, 0),
        gyro_std=0.0,
        gyro_walk_std=0.0,
        accel_walk_std=0.0,
    )
    assert sizes == expected
