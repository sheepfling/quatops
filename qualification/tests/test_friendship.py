"""End-to-end synthetic launch, orbital outages, deorbit and descent."""

import pytest

from qualification.friendship import Phase, run


def test_flight() -> None:
    scores = run(seed=41)
    assert [s.phase for s in scores] == list(Phase)
    assert scores[1].samples == 270 and scores[1].outages == 33
    assert scores[1].altitude_m == pytest.approx(200000.0)
    assert scores[-1].altitude_m == pytest.approx(0.0, abs=1e-6)
    burn = scores[2].burn
    assert burn is not None
    assert 0 < burn.mass_std_kg < 10
    assert 0 < burn.body_y_std_newtons < 25
    assert abs(burn.body_y_newtons / burn.mass_kg + 5000 / 1464) < abs(
        4950 / 1474 - 5000 / 1464
    )
    for score in scores:
        assert sum(score.probabilities.values()) == pytest.approx(1.0)
        assert score.probabilities[score.phase] > 0.9
        assert score.position_rmse_m < 10
        assert score.velocity_rmse_m_s < 0.5
