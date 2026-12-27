"""Check truth, sensor and estimator substitutions independently."""

import re
import subprocess
import sys
from dataclasses import fields, replace
from itertools import islice
from math import pi, tan
from pathlib import Path

import numpy as np
import pytest

from qualification.experiment import Experiment, Inputs, Sample, Sensors
from qualification.friendship_imu import LaunchVehicle, Mission, experiment
from qualification.inertial import Inertial
from qualification.road import Car, Drive
from qualification.trajectory import sample_times
from quatops.python import hamilton
from quatops_estimation import eskf, motion


def test_road_reconstruction() -> None:
    drive = Drive(heading_rad=pi / 2, duration_s=2.025)
    sensors = Sensors(hz=20, profile="ideal", star_period_s=None, fix_period_s=None)
    setup = Experiment(trajectory=drive, sensors=sensors)
    initial = eskf.State(
        position=(0.0, 0.0, 0.0),
        velocity=(0.0, 8.0, 0.0),
        attitude=hamilton.from_rotvec((0.0, 0.0, pi / 2)),
        accel_bias=(0.0, 0.0, 0.0),
        gyro_bias=(0.0, 0.0, 0.0),
        covariance=np.eye(15),
    )
    estimator = Inertial(gravity=lambda position: np.array([0.0, 0.0, -9.81]))
    results = list(setup.run(seed=2, initial=initial, step=estimator))
    coast = motion.FreeChain()

    def coast_step(state: eskf.State, obs: Inputs) -> eskf.State:
        return eskf.predict_motion(
            state,
            model=coast,
            dt=obs.dt,
            gyro=tuple(obs.gyro),
            gyro_std=0.01,
            gyro_walk_std=0.0002,
            accel_walk_std=0.001,
        )

    # A deliberately wrong constant-velocity law must see the very same drive.
    for actual, alternative in zip(
        results, setup.run(seed=2, initial=initial, step=coast_step), strict=True
    ):
        np.testing.assert_array_equal(actual.inputs.force, alternative.inputs.force)
        np.testing.assert_array_equal(actual.inputs.gyro, alternative.inputs.gyro)
    assert (
        np.linalg.norm(alternative.reference.position - alternative.estimate.position)
        > 1.0
    )
    assert len(results) == 41
    rate = 8 * tan(0.12) / 2.7
    for row in results:
        assert row.inputs.fix is None and row.inputs.star is None
        np.testing.assert_allclose(row.inputs.gyro, [0, 0, rate], atol=1e-12)
        assert row.inputs.force[2] == pytest.approx(9.81)
    end = results[-1]
    assert end.inputs.dt == pytest.approx(0.025)
    np.testing.assert_allclose(
        end.estimate.position, end.reference.position, atol=0.002
    )
    np.testing.assert_allclose(
        end.estimate.velocity, end.reference.velocity, atol=1e-10
    )
    np.linalg.cholesky(end.estimate.covariance)
    assert {f.name for f in fields(Inputs)} == {
        "gyro",
        "force",
        "fix",
        "star",
        "seconds",
        "dt",
    }


def _count(n: int, reading: Inputs) -> int:
    return n + int(reading.fix is not None)


def test_change_one_component_at_a_time() -> None:
    flight = experiment(Mission(powered=True))
    road = Experiment(trajectory=Drive(duration_s=4), sensors=flight.sensors)

    def blackout(sample: Sample[str], tracker: bool) -> bool:
        return sample.seconds < 3

    gap = replace(road, withheld=blackout)
    ideal = replace(road, sensors=replace(road.sensors, profile="ideal"))
    wider = replace(road, trajectory=Drive(vehicle=Car(wheelbase_m=4), duration_s=4))
    long_rate = next(wider.samples(seed=41)).body_rate
    short_rate = next(road.samples(seed=41)).body_rate
    assert long_rate is not None and short_rate is not None
    assert long_rate[2] < short_rate[2]
    full, masked, clean = [
        list(x.run(seed=41, initial=0, step=_count)) for x in (road, gap, ideal)
    ]
    assert full[-1].estimate == 4 and masked[-1].estimate == 2
    assert not np.array_equal(full[0].inputs.force, clean[0].inputs.force)
    for a, b, c in zip(full, masked, clean, strict=True):
        np.testing.assert_array_equal(a.reference.position, c.reference.position)
        np.testing.assert_array_equal(a.inputs.gyro, b.inputs.gyro)
        np.testing.assert_array_equal(a.inputs.force, b.inputs.force)
        assert a.inputs.star == c.inputs.star
        if a.inputs.seconds >= 3:
            assert a.inputs.star == b.inputs.star
            if a.inputs.fix is not None:
                assert b.inputs.fix is not None
                np.testing.assert_array_equal(
                    a.inputs.fix.position, b.inputs.fix.position
                )
    assert full[-1].inputs.star is not None


def test_swap_powered_vehicle_without_reconfiguring_sensors() -> None:
    vehicle = LaunchVehicle()
    mission = Mission(powered=True, profile="ideal", vehicle=vehicle)
    first, *rest = vehicle.stages
    stronger = replace(
        vehicle, stages=(replace(first, exhaust=first.exhaust * 1.01), *rest)
    )
    original = experiment(mission)
    variant = experiment(replace(mission, vehicle=stronger))
    assert original.sensors == variant.sensors
    assert (
        next(variant.samples(seed=11)).force[0]
        > next(original.samples(seed=11)).force[0]
    )
    with pytest.raises(ValueError, match="mass"):
        replace(first, mass=first.flow * first.duration)
    with pytest.raises(ValueError, match="powered"):
        Mission(vehicle=vehicle)
    with pytest.raises(ValueError, match="period"):
        Sensors(hz=10, fix_period_s=0.01)


def test_fractional_deadlines_and_partial_last_sample() -> None:
    setup = Experiment(
        trajectory=Drive(duration_s=0.95),
        sensors=Sensors(profile="ideal", hz=10, fix_period_s=0.1, star_period_s=0.3),
    )
    rows = list(setup.run(seed=4, initial=0, step=_count))
    assert rows[-1].estimate == 9
    assert [row.inputs.seconds for row in rows if row.inputs.star is not None] == [
        0.3,
        0.6,
        0.9,
    ]


def test_changing_cadence_never_duplicates_the_road_endpoint() -> None:
    # 0.14 * 100 rounds just above 14. A fifteenth interval would have dt=0.
    setup = Experiment(
        trajectory=Drive(duration_s=0.14), sensors=Sensors(profile="ideal", hz=100)
    )
    rows = list(setup.observations(seed=3))
    assert [row.inputs.seconds for row in rows] == [i / 100 for i in range(1, 15)]
    assert list(sample_times(0.005, 100)) == [0.005]
    assert list(sample_times(0.1 + 0.2, 10)) == [0.1, 0.2, 0.1 + 0.2]
    assert list(sample_times(0.301, 10)) == [0.1, 0.2, 0.3, 0.301]


def test_custom_burn_cutoff_occurs_once_on_the_imu_grid() -> None:
    first, *rest = LaunchVehicle().stages
    vehicle = LaunchVehicle(stages=(replace(first, duration=148.08), *rest))
    flight = experiment(Mission(powered=True, vehicle=vehicle, profile="ideal", hz=25))
    # The 3,702nd tick lands at cutoff. The next interval starts a new burn.
    cutoff, after = islice(flight.observations(seed=1), 3701, 3703)
    assert cutoff.inputs.seconds == 148.08
    assert after.inputs.seconds == pytest.approx(148.12)
    assert after.inputs.dt == pytest.approx(1 / 25)


@pytest.mark.parametrize("guide_name", ["experiments.md", "shuttle.md"])
def test_vehicle_walkthrough_runs_in_reader_order(guide_name: str) -> None:
    root = Path(__file__).resolve().parents[2]
    guide = (root / "qualification" / guide_name).read_text(encoding="utf-8")
    blocks = re.findall(r"^```python\n(.*?)^```$", guide, re.MULTILINE | re.DOTALL)
    assert blocks and len(blocks) == guide.count("```python")
    subprocess.run([sys.executable, "-c", "\n".join(blocks)], cwd=root, check=True)
