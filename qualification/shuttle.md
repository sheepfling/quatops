# Shuttle launch, orbit and gliding return

Start here to fly a second spacecraft through the same [sensor and navigation interfaces](experiments.md).
The Shuttle carries its main engines through landing, drops the solids and external
tank in flight, then glides to a fixed strip. The [capsule study](README.md#friendship-7-imu-and-imm-comparison)
ends under a canopy. Both are synthetic filter experiments.

## Run one flight

From the checkout root, use Python 3.12 or newer. Setup also runs the
qualification tests. Use a fresh directory for each configuration.
Generated traces and plots stay in `artifacts/` and out of both wheels.

```sh
python3.12 -m scripts.ci qualification quick
source .venv-qualification/bin/activate

# Fast check of the dynamics, fixed runway and two flight plots
python -m qualification.shuttle_report artifacts/shuttle/preview --preview

# Full IMU, GPS, tracker and coupled navigation replay
python -m qualification.shuttle_report artifacts/shuttle/run

# Refresh plots from the saved trace, without running the filter again
python -m qualification.shuttle_report artifacts/shuttle/run --plots-only

# Optional silent replay, with FFmpeg and libx264 available on PATH
python -m qualification.shuttle_movie artifacts/shuttle/run
```

The preview samples the same trajectory at 2 Hz and finishes in a few seconds
on the development machine. The default 10 Hz run takes a few minutes.
Open `flight.pdf` for the report. The movie uses the recorded timestamps
with extra screen time for brief phases. It shows the simulated **truth**
attitude in local downrange, left and up axes. Its right-hand plots include
estimated position and attitude errors. The gear and vehicle are schematic.

| File | What to inspect |
|---|---|
| `flight.png` | Ascent milestones, orbital altitude and rotating ground track |
| `landing.png` | Airspeed, signed bank, incidence, approach slope, flare and cross-track error |
| `navigation.png` | Error versus uncertainty, predicted acceleration error and mode probabilities |
| `consistency.png` | Local attitude error and ±2σ by axis, state NEES and innovation NIS |
| `study.json` | Editable settings for either preview or full replay |
| `scores.json` | Runway contact, whole-flight and per-phase navigation scores |
| `trace.npz` | Time-stamped truth, measurements, estimates, uncertainties and the exact input settings |
| `shuttle.mp4` | Optional 50-second animation from the trace |

Preview produces the first two plots, a two-page PDF and `study.json`.
The full report adds the navigation pages. Replotting uses the settings
embedded in the trace, so editing a separate configuration cannot relabel
an old flight.

## Try a different return

Delay deorbit by one second. This should **miss** the nominal strip by
about 5.2 km to the left. A miss is a valid result. A failed insertion or
a missed atmospheric encounter raises an error.

```sh
printf '%s\n' '{"vehicle":{"plan":{"phasing_s":1417.007}}}' > artifacts/shuttle/late.json
python -m qualification.shuttle_report artifacts/shuttle/late \
  --preview --config artifacts/shuttle/late.json
```

For more changes, copy `study.json`, edit the copy and pass `--config` to a
new run. Distances use meters, durations use seconds and angles with a
`_deg` suffix use degrees. The stored navigation assumptions are explicit
numbers. Changing the simulated sensor leaves those assumptions alone.

| Change | Edit | Effect |
|---|---|---|
| Ascent | `vehicle.boosters`, `vehicle.main` | Propellant, dry mass, burn duration and effective exhaust speed for each parallel motor group |
| Orbital maneuvering | `vehicle.orbiter`, `vehicle.plan` | Wet mass, thrust, fuel flow, burn times, complete revolutions and additional phasing time |
| Winged return | `vehicle.orbiter.airframe`, `vehicle.plan.approach` | Wing area, polar, lift and brake limits, first reversal speed, heading and roll limits |
| Target scoring | `runway` | Fixed threshold, heading, length and width used after propagation |
| Instrument errors | `sensors`, `star_min_altitude_m`, `seed` | IMU realization, receiver cadence, fix noise and tracker visibility |
| Assumed dynamics | `navigation` | Independent gyro, accelerometer and receiver noise, bias priors, switching rates and free-fall gate |

Earth rotates under the track during the orbital coast. The guidance
uses a speed schedule, bank reversals, heading capture and a lift-limited
flare. It has no automatic runway retargeting. In particular, editing the
strip cannot move the trajectory. The nominal phasing coast and first
reversal speed were fitted offline to the fixed strip.

### Refit a changed airframe offline

The same fixed plan undershoots by about 2.24 km when the effective wing
area increases from 250 to 252 m². Compare it with an explicit preflight fit.

```sh
printf '%s\n' '{"vehicle":{"orbiter":{"airframe":{"area_m2":252.0}}}}' > artifacts/shuttle/large-wing.json
python -m qualification.shuttle_report artifacts/shuttle/wing \
  --config artifacts/shuttle/large-wing.json --preview
python -m qualification.shuttle_report artifacts/shuttle/refit \
  --config artifacts/shuttle/large-wing.json \
  --preview --refit
python -m qualification.shuttle_report artifacts/shuttle/wing-replay --config artifacts/shuttle/refit/study.json
```

`--refit` or `study.refit()` runs a local two-variable solve on the
simulated footprint. Each trial integrates from the same pad. The residual
is along-track error from 670 m and cross-track error from the centerline.
For the larger wing this changes the coast from 1,416.007 to about 1,416.638 s
and first reversal from 6,237.43 to 6,235.56 m/s. The last command reads the
stored plan without fitting it again. The runway, sensors and filter stay fixed.
The 10 Hz replay took 125,000 updates and reached the strip at 102.3 m/s.

The solver expects a nearby feasible solution and can fail after major
hardware or mission changes. Its one-meter residual tolerance concerns the
simulation only. A fit does not establish that real guidance can achieve the
same accuracy. The default run never fits anything.

## Use the components directly

The [stack](shuttle.py) implements [Trajectory](trajectory.py).
[Study](shuttle_study.py) combines it with an independent instrument suite,
[orbital filter](orbital_replay.py) and [runway](winged.py). The filter also
accepts other geocentric trajectories with their own initial estimates.

```python
from dataclasses import replace
from itertools import islice

from qualification.orbital_replay import OrbitalFilter
from qualification.shuttle_study import Study

study = Study()
larger = replace(study.vehicle.orbiter.airframe, area_m2=252.0)
orbiter = replace(study.vehicle.orbiter, airframe=larger)
other = Study(vehicle=replace(study.vehicle, orbiter=orbiter))
assert other.sensors == study.sensors
assert other.navigation == study.navigation

# Compare two filters on the same launch readings.
stream = list(islice(study.experiment().observations(seed=study.seed), 100))
for bank in (study.navigation, OrbitalFilter.from_profile("ICM-42688-P", hz=10)):
    for row in bank.replay(stream, initial=study.prior()):
        if row.inputs.fix is not None:
            print(row.inputs.seconds, row.estimate.bank.dominant.name)
```

Here both filters start with the same launch prior. To also change its bias
uncertainty, build `Study(navigation=bank)` and call its `prior()`. The truth
generator has no sensor settings. The controller gets simulated state.
The estimator gets gyro and accelerometer samples, available fixes and a
perturbed launch prior. It gets no phase flags, true attitude, loads, future
maneuvers or runway information.

## What the simulation represents

This is a composite mission. The timing anchors come from several NASA
references. It uses neither telemetry nor a particular orbiter's flight
software. The intended use is estimator testing.

| Event | Nominal simulation | Reference or assumption |
|---|---|---|
| Launch | 2,030 t on a rotating Florida pad | Approximate hardware scale from [NASA's stack data, p. 6](https://www3.nasa.gov/centers/kennedy/pdf/146681main_OrbiterFleet2003R.pdf#page=6) |
| Solid separation | T+132 s at 49.7 km | [STS-1 planned ascent milestones, p. 13](https://www.nasa.gov/wp-content/uploads/2023/05/sts-001-press-kit.pdf#page=13) |
| Main cutoff and tank release | T+512 s at 118.5 km, tank released at T+531 s | Same planning table. Pitch and effective propulsion were fitted to the reference points |
| Insertion | Two finite burns ending at T+2,700 s | [Columbia's two-burn insertion](https://www.nasa.gov/history/40-years-ago-columbia-takes-flight/) inspired the sequence. Burn durations are synthetic |
| Free flight | About 250.3–251.3 km, one 89.5 min revolution plus a 23.6 min coast | Period computed from the achieved orbit |
| Entry | 121.92 km, about 29 min before contact, three bank reversals | [NASA entry and landing example, p. 2](https://www3.nasa.gov/centers/kennedy/pdf/167415main_LandingatKSC06.pdf#page=2) and [Columbia's roll reversals](https://www.nasa.gov/history/40-years-ago-space-shuttle-columbia-returns-home/) |
| Approach | 176 m/s at 3,048 m, near 20° down, preflare at 533 m | Same Kennedy landing example. Aerodynamic coefficient schedules are synthetic |
| Contact | About 671 m past the threshold at 102.4 m/s, sinking at 1.74 m/s | [Kennedy strip dimensions](https://www.nasa.gov/kennedy/partnerships/shuttlelandingfacility/) with a fictional threshold at 28.63° N, 80.70° W and heading 150° |

The integrator evolves inertial position and velocity, cumulative specific
impulse, mass and bank on a rotating spherical Earth. The solids and main
engines consume propellant concurrently. Separations remove dry mass.
The vehicle never jumps to a target state at cutoff, insertion or entry.
There is no thrust after the retrograde burn. Drag acts against co-rotating
air velocity and lift acts perpendicular to it. The glider can briefly
gain altitude while losing total rotating-frame energy.

The orientation is a smooth kinematic command fitted independently of IMU
cadence. Body +X is nose, +Y is starboard and +Z is belly. Hamilton rotations
map body to inertial axes. The model omits torque dynamics, heating, winds,
terrain, ground effect, suspension and rollout. First sea-level crossing
is a proxy for main-gear contact. `on_runway` checks only the strip footprint.
It says nothing about operational landing safety.

## Read the navigation results

The default case injects the `hg1700ag58` profile from `imu-error-model`
at 10 Hz. GPS-like position and velocity arrive every second. Star fixes are
scheduled every two seconds and withheld below 80 km on both legs.
There is no additional blackout or sky-visibility model.

Both IMM modes use a gyro-driven 15-state error-state filter with joint
position, velocity, local attitude and bias covariance. One mode uses measured
specific force plus gravity. The other uses central gravity alone for
translation. Above 0.15 m/s² of measured specific force the gate excludes
free fall. The probabilities describe competing predictors. They do not
identify a particular rocket or aerodynamic regime.

For a position-only GPS experiment, set `navigation.sensors.velocity_std`
to null. The estimator then ignores the velocity fixes and the GPS NIS
reference dimension drops from 6 to 3. Position and velocity NEES still
describe the full six-dimensional marginal.

The default filter projects the reference profile's increment variances and
initial bias covariance onto per-axis white noise and bias random walks.
The projection omits sensor cross-correlations and finite bias correlation
times. An ideal simulated IMU still uses the assumed filter uncertainty
and noisy receivers. Keep seed and cadence fixed to compare profiles.

| 10 Hz reference runs | Position RMS | Velocity RMS | Acceleration RMS | Attitude RMS |
|---|---:|---:|---:|---:|
| Seed 81889 | 0.940 m | 0.0454 m/s | 0.00716 m/s² | 0.0956° |
| Seed 81890 | 0.974 m | 0.0447 m/s | 0.00577 m/s² | 0.0806° |
| Seed 81891 | 0.974 m | 0.0457 m/s | 0.00616 m/s² | 0.0855° |

Scores use elapsed-time vector RMS, including partial intervals at events.
Acceleration uses the predicted velocity increment before endpoint
corrections. For seed 81889 the 124,992 updates retained positive-definite
fused covariance. Mean attitude NEES was 2.86 and tracker NIS was 3.02
against nominal dimension 3. GPS NIS was 5.97 against 6. Position and
velocity NEES averaged 3.65 against 6, indicating conservative uncertainty
on this run, especially in free fall. These three seeds exercise one
trajectory and do not establish statistical calibration across flight plans.

The archive uses SI units. `attitude_xyzw` stores SciPy truth in scalar-last
order. `estimate_wxyz` and `star_wxyz` use Hamilton scalar-first order.
`error` stores reference minus estimate in world position and velocity
followed by the local rotation vector in radians. `variance` holds the 15
posterior diagonal entries. `attitude_covariance` retains the 3 × 3 local
block. `posterior` columns correspond to `modes`. Missing fixes and
innovations use NaN in the archive and missing scores use null in JSON.
