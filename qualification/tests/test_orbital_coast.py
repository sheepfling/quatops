"""Synthetic coast repeatability, closed-orbit geometry and gap errors."""

import pytest
from numpy.testing import assert_allclose

from qualification import orbital_coast as coast


def test_reference_and_dropout() -> None:
    positions = coast._positions()
    assert_allclose(positions[::90], [positions[0]] * 4, atol=1e-7)
    assert positions[45, 0] == pytest.approx(-coast._A * (1 + coast._E))
    results = coast.compare(trials=1, seed=41)
    errors = {row.model: row.gap_rmse_m for row in results}
    assert errors["gravity"] < 2_000 < errors["acceleration"] < errors["velocity"]
    assert results == coast.compare(trials=1, seed=41)
    with pytest.raises(ValueError):
        coast.compare(trials=0)
