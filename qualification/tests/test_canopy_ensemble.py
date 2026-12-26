"""Paired sampling and time-weighted statistical diagnostics."""

from pathlib import Path

import numpy as np
import pytest

from qualification.canopy_ensemble import design, score
from qualification.friendship import CanopyStress


def test_design_pairs_cases_without_reusing_a_seed_across_blocks() -> None:
    flights = list(design(seed=128, blocks=8))
    assert flights == list(design(seed=128, blocks=8))
    seeds = {f.seed for f in flights}
    assert len(seeds) == 8
    assert seeds.isdisjoint(f.seed for f in design(seed=127, blocks=4))
    for seed in seeds:
        block = [f for f in flights if f.seed == seed]
        assert {f.canopy_stress for f in block} == set(CanopyStress)
        assert len({f.inflation_s for f in block}) == 1
        assert all(2 <= f.inflation_s <= 9 for f in block)


def test_diagnostics_split_the_crossing_interval_and_count_only_fixes(
    tmp_path: Path,
) -> None:
    path = tmp_path / "trace.npz"
    np.savez(
        path,
        seconds=[100, 110, 120, 122],
        phase=["entry", "chute", "chute", "chute"],
        modes=["chute/scalar", "chute/oscillating", "chute/wind"],
        canopy_stress="combined",
        seed=3,
        inflation_s=4.0,
        posterior=np.eye(3)[[0, 0, 1, 2]],
        pv_nees=[0, 3, 15, 1],
        error=np.zeros((4, 15)),
        pv_white=np.array([[np.nan] * 6, [1] * 6, [np.nan] * 6, [2] * 6]),
    )
    result = score(path)
    assert result.handoff_nees == pytest.approx(7)
    assert result.settled_nees == pytest.approx(77 / 7)
    assert result.nees == pytest.approx(182 / 22)
    assert result.coverage == pytest.approx(12 / 22)
    assert result.nis == pytest.approx(15)
    assert result.winner == "chute/oscillating"
    assert result.expected_mass == pytest.approx(5 / 7)
