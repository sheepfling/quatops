# Change the vehicle, sensors or estimator

The same sampling and replay code drives a car, flies a Friendship 7 capsule
and returns a [winged Shuttle](shuttle.md) to a fixed runway. Run these examples
in order from the repository root after [qualification setup](README.md#everyday-development).

| Change | Owner | What stays fixed |
|---|---|---|
| Wheelbase or flight hardware | [Car](road.py), [LaunchVehicle](friendship_imu.py) or [Shuttle](shuttle.py) | Sensor settings and estimator assumptions |
| Driver commands or flight conditions | [Drive](road.py), [Flight](friendship_imu.py) or [Plan](shuttle.py) | Instrument model |
| IMU, GPS and attitude fixes | [Sensors](experiment.py) | Vehicle and continuous motion |
| Tracking algorithm | `step` passed to [Experiment.run](experiment.py) | Truth and measurements for the same seed |
| Hypotheses and switching | [Navigation setup](#compare-imm-banks-on-one-drive) | The recorded measurements and reference labels |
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

## Compare IMM banks on one drive

From the repository root, try the built-in road study, change just the
simulated wheelbase, or supply the [navigation JSON](../packages/quatops-estimation/examples/navigation.json).

```sh
.venv-qualification/bin/python -m qualification.road_imm
.venv-qualification/bin/python -m qualification.road_imm --wheelbase-m 3.4
.venv-qualification/bin/python -m qualification.road_imm --navigation packages/quatops-estimation/examples/navigation.json
```

The default experiment uses a 2.7 m car, 20 Hz IMU and 1 Hz GPS. The
[default bank](road_imm.json) assumes 2.8 m and compares bicycle motion
with coasting. Both use the gyro. The bicycle predictor uses assumed wheel
commands. To change only the estimator, copy that file and pass its path to
`--navigation`. Edit `controls.wheelbase` in meters, `speed` in m/s, or
`steering` in radians. The same file sets the switching law and assumed
sensor noise. The third command substitutes coasting and braking.

The [runner](road_imm.py) validates the document once. You can also supply
a custom Python bank directly, as in the [flight example](#replay-a-different-bank-on-the-flight).

For a controlled comparison, change only the switching law. Continue the
50 Hz Python walkthrough above. Store the short recording once and treat
its arrays as read-only. For long runs, stream `observations` directly.

```python
from qualification.imm_replay import replay
from qualification.imm_scores import summarize
from qualification.road_imm import navigation
from quatops_estimation.switching import FixedTransition

readings = list(road.observations(seed=41))
setup = navigation(prior)
fixed = FixedTransition(
    names=("free", "rolling"),
    probabilities=np.array([[0.99, 0.01], [0.01, 0.99]]),
)
alternative = replace(setup, bank=replace(setup.bank, switching=fixed))
for settings in (setup, alternative):
    scores = summarize(replay(readings, setup=settings))
    for s in scores:
        print(s.phase, s.velocity_m_s, s.mean_probabilities)
```

Each row of the matrix is a source, each column a destination. A fixed
probability applies **per prediction**. Use `ContinuousTimeMarkov` for rates
per second, especially with varying intervals. A `ScheduledTransition` uses
elapsed time and requires a sample boundary at each change. Unconfigured
switching in this replay keeps mode membership fixed through prediction.
Corrections can still reweight the modes.

For an example of temporary eligibility, withhold rolling until wheel
commands are available. The callback can inspect the previous bank and
the current measurements. It receives no truth labels.

```python
from qualification.experiment import Inputs
from quatops_estimation.imm import Bank

def wheel_commands(bank: Bank, inputs: Inputs) -> set[str] | None:
    return {"free"} if inputs.seconds <= 1.0 else None

rows = replay(readings, setup=setup, eligible=wheel_commands)
for row in rows:
    if row.inputs.fix is not None:
        print(row.inputs.seconds, row.estimate.bank.dominant.name)
```

The runner conditions each source row on the permitted names. Return
`None` to allow all. Unknown or empty selections and active sources with
no reachable destination raise `ValueError`. A mode at zero mass can
return when the policy permits an incoming transition. Use `on_transition`
to inspect named transition matrices and joint masses.

To supply your own models, build a [Bank](../packages/quatops-estimation/docs/imm.md)
and call `SensorConfig(...).initialize(bank)` with the filter's assumed
noise. Sensor settings left at `None` disable those corrections. The
simulated `Sensors.lever_arm` and assumed `SensorConfig.lever_arm` are
independent GPS antenna offsets in body meters. Both velocity observations
refer to the navigation origin.

## Change the spacecraft

Choose [Shuttle](shuttle.md) for parallel solids and main engines, two
orbital burns, unpowered bank reversals and runway contact. It supplies a
different trajectory to the same `Experiment` and `replay` interfaces.
The example below changes the hardware of the Friendship 7 capsule.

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

## Replay a different bank on the flight

For a ready-made version of this two-mode bank, see
[OrbitalFilter](orbital_replay.py) and its
[profile-based setup](shuttle.md#use-the-components-directly).

The same runner can compare measured specific force against central gravity.
This small example assumes both modes start in free fall. The `model`
callback binds the current IMU reading to the active accelerometer mode
**after mixing**, so gravity uses the incoming state even on reactivation.
The eligibility threshold is an illustrative assumption in m/s².

```python
from itertools import islice

from qualification.friendship import CanopyStress
from qualification.friendship_imu import gravity, initial_state
from quatops_estimation.eskf import MotionModel, TranslationModel
from quatops_estimation.imm import Mode
from quatops_estimation.navigation_config import Gravity, ModeConfig, SensorConfig
from quatops_estimation.process_noise import WhiteNoise
from quatops_estimation.switching import ContinuousTimeMarkov

mission = Mission(seed=81889, powered=True, lifting=True, inflation_s=5.0,
                  canopy_stress=CanopyStress.COMBINED)
flight = experiment(mission)
launch = initial_state(mission.seed)
strapdown = Inertial(gravity=gravity)
ballistic = ModeConfig(
    name="Newton", probability=0.0, spectral_density=1e-6,
    motion=Gravity(kind="gravity", mu=3.986004418e14),
).initialize(launch)
measured = replace(
    ballistic, name="accelerometer", probability=1.0,
    process_noise=WhiteNoise(driver="CWCA", spectral_density=0.0001),
)
switching = ContinuousTimeMarkov(
    names=(measured.name, ballistic.name),
    generator=np.array([[-0.1, 0.1], [0.002, -0.002]]),
)
bank = Bank(modes=(measured, ballistic), switching=switching)
settings = SensorConfig(
    gyro_density=strapdown.gyro_density, gyro_walk_std=strapdown.gyro_walk,
    accel_walk_std=strapdown.accel_walk, position_std=3.0,
    velocity_std=0.15, attitude_std=0.005,
).initialize(bank)

def allowed(bank: Bank, inputs: Inputs) -> set[str] | None:
    return {measured.name} if np.linalg.norm(inputs.force) > 0.5 else None

def motion(inputs: Inputs, mode: Mode) -> MotionModel | TranslationModel:
    if mode.name == measured.name:
        return strapdown.model(mode.state, inputs)
    return mode.model

stream = flight.observations(seed=mission.seed)
rows = replay(islice(stream, 25), setup=settings, eligible=allowed, model=motion)
for segment in summarize(rows):
    print(segment.phase, segment.attitude_deg, segment.mean_probabilities)
```

Use `stream` in place of `islice(stream, 25)` on a fresh run for the whole
mission. Each observation supplies the gyro to the bank. The accelerometer
only drives models that use it. If an input affects prediction, account for
its correlation before using it again as an observation.

## Read the results

- `row.estimate.bank` holds the posterior modes and their full local states.
  `row.estimate.state` contains the fused navigation state and 15 × 15
  covariance, including between-mode spread.
- `summarize` gives one record per consecutive phase, including repeated
  visits. Mode names are independent of phase labels. Position, velocity,
  acceleration and attitude are time-weighted vector RMS in m, m/s, m/s²
  and degrees. Acceleration uses the predicted change in fused velocity
  over the interval, before GPS or tracker correction.
- PV and local attitude NEES use the posterior and have nominal dimensions
  6 and 3. A singular marginal makes that segment's corresponding NEES
  unavailable. Mode probabilities are time-weighted posterior means.
- NIS counts received and enabled fixes. GPS uses the joint pre-correction
  covariance of the enabled channels (3 or 6 components). The tracker uses
  the attitude prior **after** GPS (3 components). Missing statistics are
  `None` in Python and `null` in JSON.

For preintegrated blocks, aero coefficients, canopy evidence and flight
event times, use the [detailed flight study](friendship_bank.py). It shares
the bank, correction and scoring code. Its acceleration RMS measures the
IMU reconstruction, and it retains a stricter covariance check. Pass
`rates=FlightRates(phase=0.02, drag=0.04)` from `qualification.friendship`,
or use `--phase-refresh` and `--mode-refresh` in inverse seconds. These
adjust the base group and within-group refresh rates. The orbital preset
owns the phase gates and adaptive canopy rules. Use `--blind` to base
eligibility on measurements and estimates.

## Add a trajectory

Implement the [Trajectory protocol](trajectory.py) with an initial SciPy
body-to-world rotation and a callable accepting sample Hz. Yield successive
`Truth` records with increasing time, world position and velocity, interval
acceleration, attitude and cumulative non-gravitational world impulse per
unit mass in m/s. Start the impulse at zero. Supply **cumulative** impulse,
since the simulated IMU takes differences between endpoints. A phase label
can be any type. Use `qualification.trajectory.sample_times(duration_s, hz)`
for each continuous arc. It includes the exact end once and keeps a final
partial interval. Add the elapsed time of previous arcs for the absolute
timestamp. The [road model](road.py) shows a non-orbital example.

Run the walkthrough and its independent substitution checks from the
repository root.

```sh
.venv-qualification/bin/python -m pytest -q \
  qualification/tests/test_experiment.py \
  qualification/tests/test_imm_replay.py
```
