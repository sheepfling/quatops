"""Model selection with continuous state and abrupt load changes."""

from qualification.aerospace_imm import compare


def test_lateral_load_and_return_to_drag() -> None:
    drag, turn, recovery = compare(trials=3)
    assert drag.final_cvac_probability < 0.2
    assert turn.final_cvac_probability > 0.8
    assert recovery.final_cvac_probability < 0.2
    assert turn.imm_rmse_m_s < min(turn.csac_rmse_m_s, turn.cvac_rmse_m_s)
    assert recovery.imm_rmse_m_s < min(recovery.csac_rmse_m_s, recovery.cvac_rmse_m_s)
