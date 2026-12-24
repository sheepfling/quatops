"""Smoke test the full and factored algorithm matrix on identical observations."""

from typing import get_args

from numpy.testing import assert_allclose

from qualification.filter_methods import compare
from quatops_estimation.filtering import Algorithm


def test_algorithm_replay() -> None:
    rows = compare(trials=3)
    for name in (*get_args(Algorithm.__value__), "hybrid"):
        full, factored = [r for r in rows if r.algorithm == name]
        assert not full.square_root and factored.square_root
        assert_allclose(full.velocity_nees.mean, factored.velocity_nees.mean, rtol=1e-8)
        assert_allclose(full.velocity_rmse_m_s, factored.velocity_rmse_m_s, rtol=1e-8)
