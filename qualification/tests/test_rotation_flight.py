"""Verify star visibility, matched inputs and rotational report semantics."""

from collections.abc import Iterator
from dataclasses import replace
from json import loads
from pathlib import Path

import numpy as np
import pytest

from qualification import friendship as flight
from qualification import friendship_imu as replay
from qualification import rotation_flight as study
from qualification.friendship_imu import Mission, Sample
from qualification.rotation_report import check_navigation, render


def test_gate_preserves_draws_and_respects_outage() -> None:
    gated = replay._Aiding(Mission())
    control = replay._Aiding(Mission(star_min_altitude_m=0))
    first = next(replay.samples(Mission()))
    for i, altitude in enumerate(
        (79999.0, 80000.0, 81000.0, 79000.0, 81000.0), start=1
    ):
        sample = replace(
            first,
            seconds=float(2 * i),
            position=np.array([flight._R + altitude, 0.0, 0.0]),
        )
        expected = control.star(sample)
        assert expected is not None
        assert gated.star(sample) == (expected if altitude >= 80000 else None)
    assert (
        gated.star(
            replace(sample, seconds=12.0, phase=flight.Phase.ENTRY, phase_seconds=610.0)
        )
        is None
    )
    for invalid in (-1.0, float("inf"), float("nan")):
        with pytest.raises(ValueError, match="altitude"):
            Mission(star_min_altitude_m=invalid)


def test_shared_rotation_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    mission = Mission(powered=True, hz=2)
    first = next(replay.samples(Mission()))

    def short_stream(settings: Mission) -> Iterator[Sample]:
        for i in range(1, 13):
            yield replace(
                first,
                seconds=i / settings.hz,
                dt=0.5,
                body_rate=np.zeros(3),
                position=np.array([flight._R + (90000 if i <= 8 else 1000), 0.0, 0.0]),
            )

    monkeypatch.setattr(replay, "samples", short_stream)
    other = tmp_path / "other"
    for directory, seed in [(tmp_path, mission.seed), (other, mission.seed + 1)]:
        study.capture(directory / "sensors.npz", replace(mission, seed=seed))
        for predictor in study.Predictor:
            study._fly(
                study._Trial(
                    directory=directory,
                    predictor=predictor,
                    acceleration_density=1e-5,
                    jerk_density=1e-4,
                )
            )
    with np.load(tmp_path / "sensors.npz", allow_pickle=False) as archive:
        nav = dict(archive)
    nav["attitude_xyzw"] = np.roll(nav["truth_wxyz"], -1, axis=1)
    check_navigation(tmp_path, nav)
    with pytest.raises(ValueError, match="star_min_altitude_m"):
        check_navigation(tmp_path, {**nav, "star_min_altitude_m": np.asarray(0.0)})
    with pytest.raises(ValueError, match="trajectory"):
        check_navigation(tmp_path, {**nav, "phase": np.array(["coast"] * 12)})
    with pytest.raises(ValueError, match="distinct"):
        render(tmp_path, additional=[tmp_path])
    render(tmp_path, additional=[other])
    assert (tmp_path / "first-star.png").is_file()
    assert (tmp_path / "calibration.png").is_file()
    report = loads((tmp_path / "scores.json").read_text())
    scores = report["predictors"]
    assert report["seeds"] == [mission.seed, mission.seed + 1]
    assert report["first_star_s"] == 2.0
    second = report["additional_predictors_by_seed"][str(mission.seed + 1)]
    for name, sections in report["calibration"].items():
        squared = [
            data[name]["flight"]["attitude_deg"]["rms"] ** 2
            for data in (scores, second)
        ]
        assert sections["flight"]["attitude_rms_deg"] == pytest.approx(
            np.sqrt(np.mean(squared))
        )
        assert sections["before_first_star"]["tracker_nis"] is None
    assert (tmp_path / "rotation.pdf").read_bytes().startswith(b"%PDF")
    for model in study.Predictor:
        row = scores[model]["flight"]
        assert row["star_fixes"] == 2
        assert scores[model]["below_gate"]["tracker_nis"] is None
        assert row["interval_rate_rms_deg_s"] >= 0
        if model == study.Predictor.GYRO:
            assert row["gyro_nis"] is row["endpoint_rate_deg_s"] is None
        else:
            assert row["gyro_nis"] >= 0
            rate = row["endpoint_rate_deg_s"]
            assert rate["nees"] >= 0
            assert np.trace(rate["mean_covariance"]) == pytest.approx(
                rate["predicted_rms"] ** 2
            )
