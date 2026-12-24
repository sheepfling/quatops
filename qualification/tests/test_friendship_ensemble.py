"""Paired mission noise, model mismatch and transition scoring."""

from dataclasses import replace

import pytest

from qualification import friendship as flight
from qualification.friendship import Conditions, DragModel, Phase
from qualification.friendship_ensemble import Switch, compare
from quatops_estimation.forces import TranslationalDynamics


def test_paired_flights() -> None:
    reports = compare(seed=41, first_trial=1, trials=1)
    nominal = reports["nominal"].trials[0]
    varied = reports["varied"].trials[0]
    assert nominal.index == varied.index == 1
    assert nominal.conditions == Conditions()
    assert 1.04 < varied.conditions.density_scale < 1.05
    assert 5000 < varied.conditions.thrust_n < 5050
    assert 1500 < varied.conditions.mass_kg < 1510
    for phase in (Phase.ASCENT, Phase.COAST):
        assert nominal.endpoints[phase] == varied.endpoints[phase]
        assert nominal.endpoints[phase].attitude_nees > 0
    assert nominal.endpoints[Phase.RETRO] != varied.endpoints[Phase.RETRO]
    for study in reports.values():
        assert study.detections == dict.fromkeys(Switch, 1)
        trial = study.trials[0]
        assert not trial.premature_canopy
        assert trial.delays_s[Switch.IGNITION] == 1
        assert trial.delays_s[Switch.CUTOFF] == 1
        assert trial.delays_s[Switch.DEPLOYMENT] == 0.5
        drag = trial.delays_s[Switch.DRAG]
        assert drag is not None and 0 < drag < 1200
        for stats in study.consistency.values():
            assert stats.pv_nis.expected == stats.pv_nees.expected == 6
            assert stats.attitude_nees.expected == 3
    # Positive control for the fixed-density filter under a large truth offset.
    landing = reports["varied"].consistency[Phase.CHUTE].pv_nees
    assert landing.mean > landing.upper
    assert landing.mean > nominal.endpoints[Phase.CHUTE].pv_nees


def test_invalid_trial_range() -> None:
    with pytest.raises(ValueError, match="positive trials"):
        compare(trials=0)
    with pytest.raises(ValueError, match="first_trial"):
        compare(first_trial=-1)


def test_drag_hypotheses() -> None:
    for choice in (DragModel.CONSTANT, DragModel.OU):
        bank = flight._initial(drag=choice)
        for mode in bank.modes:
            if mode.name not in (Phase.ENTRY, Phase.CHUTE):
                assert "drag" not in mode.state.parameters
                continue
            assert isinstance(mode.model, TranslationalDynamics)
            assert mode.enter is not None
            initial = mode.enter(bank.modes[0].state)
            nominal = initial.parameters["drag"]
            high = 1.1 * nominal
            updated = replace(initial, parameters={"drag": high})
            predicted = mode.model(updated, 0.1)
            if choice == DragModel.OU:
                assert nominal < predicted.parameters["drag"] < high
                assert predicted.noise is not None
            else:
                assert predicted.parameters["drag"] == high
                assert predicted.noise is None
