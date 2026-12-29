"""Paired mission noise, model mismatch and transition scoring."""

from dataclasses import replace

import pytest

from qualification import friendship as flight
from qualification import friendship_ensemble as ensemble
from qualification.friendship import CANOPY_DRAG, Conditions, DragModel, Phase, Profile
from qualification.friendship_ensemble import Endpoint, Switch, compare, compare_drag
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
        assert study.tracking is not None and study.tracking.outside_s == 0.0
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
    with pytest.raises(ValueError, match="positive trials"):
        compare_drag(profile=Profile.PULSE, trials=0)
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


def test_canopy_forcing() -> None:
    assert Profile.CYCLIC.multiplier(59.5, 0.5) == pytest.approx(1.04)
    assert Profile.CYCLIC.multiplier(100.0) == pytest.approx(0.96)
    assert Profile.PULSE.multiplier(39.5, 0.5) == 1.0
    assert Profile.PULSE.multiplier(40.0) == 1.15
    assert Profile.PULSE.multiplier(79.5, 0.5) == 1.15
    assert Profile.PULSE.multiplier(80.0) == 1.0
    assert Profile.SUSTAINED.multiplier(200.0) == 1.15
    end = {}
    for profile in Profile:
        history = flight._history(Conditions(profile=profile))
        canopy = [e for e in history if e.phase == Phase.CHUTE]
        assert sum(e.dt for e in canopy) > 200
        end[profile] = canopy[240].truth.position[0]
    assert len(set(end.values())) == len(Profile)


def test_recovery_needs_five_uninterrupted_seconds() -> None:
    truth = Conditions(profile=Profile.PULSE)
    normal = Endpoint(
        pv_nees=6.0,
        attitude_nees=3.0,
        pv_nis=6.0,
        position_m=2.0,
        velocity_m_s=0.1,
        drag_coefficient=CANOPY_DRAG,
    )
    high = replace(normal, drag_coefficient=CANOPY_DRAG * 1.15)
    samples = {tick / 2: high if tick <= 160 else normal for tick in range(81, 401)}
    score = ensemble._canopy(samples, truth)
    assert score.drag_rmse_pct == pytest.approx(0.0)
    assert score.outside_s == 40.0
    assert score.recovery_s == 5.0
    samples[84.5] = high
    assert ensemble._canopy(samples, truth).recovery_s == 9.5
    assert ensemble._canopy(dict.fromkeys(samples, high), truth).recovery_s is None


def test_three_drag_hypotheses_preserve_phase_odds() -> None:
    bank = flight._initial(drag=DragModel.IMM)
    phases = [flight._phase(m) for m in bank.modes]
    for active in ((Phase.COAST, Phase.ENTRY), (Phase.ENTRY, Phase.CHUTE)):
        matrix = flight._FlightSwitching(available=active).matrix(bank.modes, dt=0.5)
        for source, row in zip(phases, matrix, strict=True):
            assert sum(row) == pytest.approx(1.0)
            for phase in active:
                mass = sum(
                    p for p, dest in zip(row, phases, strict=True) if dest == phase
                )
                expected = (
                    0.5 if source not in active else (0.99 if source == phase else 0.01)
                )
                assert mass == pytest.approx(expected)
    for phase in (Phase.ENTRY, Phase.CHUTE):
        modes = [m for m in bank.modes if m.state_group == phase]
        assert len(modes) == 3
        assert len({m.name for m in modes}) == 3
        assert all(isinstance(m.model, TranslationalDynamics) for m in modes)


def test_drag_imm_pulse_response() -> None:
    trial = ensemble._trial(41, 0, True, DragModel.IMM, Profile.PULSE)
    canopy = trial.canopy
    assert canopy is not None
    assert trial.delays_s[Switch.DEPLOYMENT] == 0.5
    assert not trial.premature_canopy
    assert canopy.recovery_s is not None and canopy.recovery_s < 40.0
    assert canopy.position_rmse_m < 2.0
    for sample in (canopy.at_42_s, canopy.at_80_s, canopy.at_82_s, canopy.at_120_s):
        assert sample.drag_weights is not None
        assert sum(sample.drag_weights.values()) == pytest.approx(1.0)
        assert len(sample.drag_weights) == 3
    assert canopy.at_80_s.drag_coefficient is not None
    assert canopy.at_80_s.drag_coefficient > 1.10 * CANOPY_DRAG
    assert canopy.at_42_s.drag_weights is not None
    assert canopy.at_42_s.drag_weights["chute/adaptive"] > 0.9
    assert canopy.at_80_s.drag_weights is not None
    assert canopy.at_80_s.drag_weights["chute/constant"] > 0.8


def test_elapsed_time_refresh_preserves_phase_and_drag_probabilities() -> None:
    bank = flight._initial(drag=DragModel.IMM)
    model = flight._FlightSwitching(
        available=(Phase.ENTRY, Phase.CHUTE), rates=flight.FlightRates()
    )
    half = model.matrix(bank.modes, dt=0.5)
    full = model.matrix(bank.modes, dt=1.0)
    assert half @ half == pytest.approx(full, abs=1e-13)
    with pytest.raises(ValueError):
        flight.FlightRates(phase=-1.0)
