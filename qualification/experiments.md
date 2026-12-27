# Change the vehicle, sensors or estimator

Friendship 7 is one experiment. The same sampling and replay code can drive
a car on level ground. Run the examples in order from the repository root
after [qualification setup](README.md#everyday-development).

| Change | Owner | What stays fixed |
|---|---|---|
| Wheelbase or flight hardware | [Car](road.py) or [LaunchVehicle](friendship_imu.py) | Sensor settings and estimator assumptions |
| Driver commands or flight conditions | [Drive](road.py) or [Flight](friendship_imu.py) | Instrument model |
| IMU, GPS and attitude fixes | [Sensors](experiment.py) | Vehicle and continuous motion |
| Tracking algorithm | `step` passed to [Experiment.run](experiment.py) | Truth and measurements for the same seed |
| Phase-specific outages | `withheld` callback | Future noise draws for the same schedule |

## Run a road turn

This example starts at the origin, facing world x, with an 8 m/s initial
velocity. The initial estimate is supplied explicitly. A generic inertial
filter gets no wheelbase, steering command or true position.

```python
from dataclasses import replace
import numpy as np

from qualification.experiment import Experiment, Sensors
from qualification.inertial import Inertial
from qualification.road import Car, Drive
from quatops_estimation.eskf import State

drive = Drive(vehicle=Car(wheelbase_m=2.7), speed_m_s=8.0, steering_rad=0.12)
road = Experiment(
    trajectory=drive,
    sensors=Sensors(profile="ICM-42688-P", hz=50, star_period_s=None),
)
prior = State(
    position=(0., 0., 0.), velocity=(8., 0., 0.),
    attitude=(1., 0., 0., 0.),
    accel_bias=(0., 0., 0.), gyro_bias=(0., 0., 0.),
    covariance=np.diag(np.repeat([1., .2, .05, .1, .01], 3) ** 2),
)
filter_model = Inertial(gravity=lambda position: np.array([0., 0., -9.81]))
for row in road.run(seed=41, initial=prior, step=filter_model):
    if row.inputs.fix is not None:
        error = row.reference.position - row.estimate.position
        print(row.inputs.seconds, np.linalg.norm(error))
```

## Vary one assumption at a time

```python
longer = replace(road, trajectory=replace(drive, vehicle=Car(wheelbase_m=3.4)))
better_imu = replace(road, sensors=replace(road.sensors, profile="hg1700ag58"))
less_gps = replace(road, sensors=replace(road.sensors, fix_period_s=5.0))
different_tuning = replace(filter_model, gyro_density=0.002)
```

Repeat `run` with the same seed, initial estimate and deterministic trajectory
for a paired filter comparison. Use a new initial state if your step mutates
its input. Each step receives the last estimate and [Inputs](experiment.py)
with time, interval, gyro, specific force and optional endpoint fixes.
Score against `row.reference` only after prediction and correction.
Sensor standard deviations describe injected errors. Filter standard
deviations describe the estimator's assumptions and stay independent.

Changing profile preserves the motion and aiding draws at fixed cadence.
Changing Hz changes the sampling grid. To hide observations while keeping
later draws paired, supply a callback `withheld(sample, tracker)` returning
true during a blackout. The tracker flag is false for GPS. Set a receiver's
period to `None` to disable it throughout.

## Change the spacecraft

```python
from qualification.friendship_imu import LaunchVehicle, Mission, experiment

capsule = LaunchVehicle(canopy_drag=0.06, deployment_altitude_m=3500.)
mission = Mission(powered=True, vehicle=capsule, inflation_s=5.0)
flight = experiment(mission)
other_imu = replace(flight, sensors=replace(flight.sensors, profile="ICM-42688-P"))
first = next(other_imu.samples(seed=mission.seed))
```

The original flight commands still accept `Mission`. Hardware overrides
affect powered truth only. Changing stage flow, burn duration or guidance can
prevent orbital insertion. The orbital preset owns the 80 km tracker gate,
coast GPS blackout and entry outages. Reuse only `flight.sensors` for a new
trajectory to leave those rules behind. A flight prior and gravity law must
use the same inertial frame as the flight. The road example uses local z-up.

The Friendship 7 IMM, its eligibility rules and phase reports remain orbital
studies. Changing physical truth deliberately leaves those hypotheses alone.
Use a new estimator step for a different hypothesis bank.

## Add a trajectory

Implement the [Trajectory protocol](trajectory.py) with an initial SciPy
body-to-world rotation and a callable accepting sample Hz. Yield successive
`Truth` records with increasing time, world position and velocity, interval
acceleration, attitude and cumulative non-gravitational world impulse per
unit mass in m/s. Start the impulse at zero. Supply **cumulative** impulse,
since the simulated IMU takes differences between endpoints. A phase label
can be any type. The [road model](road.py) shows a non-orbital example.

Run `.venv-qualification/bin/python -m pytest -q qualification/tests/test_experiment.py`
to check independent substitutions and paired draws.
