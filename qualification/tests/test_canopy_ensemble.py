"""Paired sampling and time-weighted statistical diagnostics."""

from dataclasses import replace
from math import exp, pi
from pathlib import Path

import numpy as np
import pytest

from qualification.canopy_ensemble import design, score
from qualification.canopy_truth import CanopyProfile, Gust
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


def test_randomized_profiles_preserve_the_paired_design() -> None:
    baseline = list(design(seed=128, blocks=8))
    flights = list(design(seed=128, blocks=8, randomize_canopy=True))
    assert [replace(m, canopy_profile=None) for m in flights] == baseline
    assert flights == list(design(seed=128, blocks=8, randomize_canopy=True))
    assert len({m.canopy_profile for m in flights}) == 8
    for seed in {m.seed for m in flights}:
        profiles = {m.canopy_profile for m in flights if m.seed == seed}
        assert len(profiles) == 1
        profile = profiles.pop()
        assert profile is not None
        assert profile == CanopyProfile.from_json(profile.to_json())
        assert profile == CanopyProfile.draw(profile.seed)
        low, mid, high = profile.gusts
        assert (
            0.015
            <= low.frequency_hz
            <= 0.05
            <= mid.frequency_hz
            <= 0.12
            <= high.frequency_hz
            <= 0.3
        )
        assert 0.12 <= profile.swing_hz <= 0.25
        assert 0.035 <= profile.swing_fraction <= 0.09
        assert 0.001 <= profile.decay_per_s <= 0.006


def test_gust_superposition_and_swing_envelope() -> None:
    profile = replace(
        CanopyProfile.draw(7),
        direction_rad=pi / 2,
        speed_m_s=4,
        gusts=(
            Gust(direction_rad=0, amplitude_m_s=2, frequency_hz=0.25, phase_rad=0),
            Gust(
                direction_rad=pi / 2,
                amplitude_m_s=1,
                frequency_hz=0.5,
                phase_rad=pi / 2,
            ),
        ),
        swing_hz=0.25,
        swing_phase_rad=0,
        swing_fraction=0.08,
        decay_per_s=0.005,
    )
    initial = profile.wind(1.0)
    assert initial.east == pytest.approx(2)
    assert initial.north == pytest.approx(3)
    assert profile.wind(3.0).east == pytest.approx(-2)
    assert profile.swing(1.0) == pytest.approx(0.08 * exp(-0.005))
    assert profile.swing(201.0) == pytest.approx(profile.swing(1.0) * exp(-1))
    assert initial == profile.wind(1.0)
    with pytest.raises(ValueError):
        replace(profile, decay_per_s=-0.01)
    with pytest.raises(ValueError):
        replace(profile.gusts[0], frequency_hz=float("nan"))


def test_stratified_design_balances_direction_and_overlaps_frequency() -> None:
    trials = list(design(seed=129, blocks=8, stratified=True))
    assert trials == list(design(seed=129, blocks=8, stratified=True))
    controls = list(design(seed=129, blocks=8))
    assert [replace(m, canopy_profile=None) for m in trials] == controls
    sectors = set()
    frequencies = set()
    for mission in trials:
        profile = mission.canopy_profile
        assert profile is not None
        sectors.add(int(profile.direction_rad * 8 / (2 * pi)))
        frequencies.add(profile.swing_hz)
        assert profile.gusts[-1].frequency_hz == profile.swing_hz
    assert sectors == set(range(8))
    assert len(frequencies) == 8
    assert min(frequencies) == 0.08
    assert max(frequencies) == 0.325
    with pytest.raises(ValueError):
        list(design(seed=129, blocks=1, stratified=True))
    with pytest.raises(ValueError):
        list(design(seed=129, blocks=8, stratified=True, randomize_canopy=True))
