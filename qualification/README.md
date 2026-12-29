# Attitude and inertial filter qualification

To [change the vehicle, sensors or estimator](experiments.md), start with a
road turn, fly the [Shuttle to a runway](shuttle.md) or configure the powered
Friendship 7 capsule preset. The
[IMM replay guide](experiments.md#compare-imm-banks-on-one-drive) shows how
to supply a bank, change its switching law and score arbitrary phase labels.

For a new process or sensor, start with the [custom model checks](../packages/quatops-estimation/docs/verification.md#verify-a-custom-model).
The quick run below exercises those checks on a 15-dimensional inertial prior.

## Everyday development

From the repository root, run the editable checks with Python 3.12+.

```sh
python3.12 -m scripts.ci qualification quick
```

This creates `.venv-qualification` on first use and runs simulation lint,
type checks and tests. Repeat without reinstalling. After changing
dependencies use `python3.12 -m scripts.ci qualification` to refresh
the environment.
On Windows use `.venv-qualification\Scripts\python.exe` in the commands below.

| Change | Focused test after setup |
|---|---|
| State geometry, dynamics, noise or Davis partitions | `.venv-qualification/bin/python -m pytest -q packages/quatops-estimation/tests/test_inference.py` |
| Sensor residuals, covariance or gating | `.venv-qualification/bin/python -m pytest -q packages/quatops-estimation/tests/test_measurements.py` |
| [Road and flight IMM replay](experiments.md#compare-imm-banks-on-one-drive) | `.venv-qualification/bin/python -m pytest -q qualification/tests/test_imm_replay.py` |
| Generic model switching | `.venv-qualification/bin/python -m pytest -q packages/quatops-estimation/tests/test_mixture.py` |
| [Custom history replay](../packages/quatops-estimation/docs/verification.md#replay-a-custom-model-against-truth) | `.venv-qualification/bin/python -m pytest -q packages/quatops-estimation/tests/test_replay.py qualification/tests/test_attitude_replay.py` |
| [Shuttle launch, orbit and gliding return](shuttle.md) | `.venv-qualification/bin/python -m pytest -q qualification/tests/test_shuttle.py` |
| End-to-end replay | `.venv-qualification/bin/python -m pytest -q qualification/tests/test_fusion.py` |

Before submission also run `python3.12 -m scripts.ci --package quatops-estimation`.
That builds isolated wheels and runs the estimator guides in a clean
interpreter before installing optional dependencies. Keep runnable Python
blocks in walkthrough order. Use a text fence for incomplete fragments.

## Compare rotational predictors

Friendship IMU simulations now admit star tracker fixes at **80 km and above**
on both ascent and descent. Set `--star-min-altitude-m` to change that
scenario assumption. Visibility uses simulated height above the spherical
Earth. The simulator discards the scheduled noise draw below the gate so
later readings remain paired. The estimator receives only available fixes.
There is no additional horizon, cloud, daylight or field-of-view model.
The existing timed tracker outage still applies.

For GPS and accelerometer aiding, see [coupled navigation and MP4 replay](#compare-angular-predictors-in-coupled-navigation).
For rotation alone, run the four predictors on one shared stream
per instrument. Use a fresh directory for each capture. Rerun just
`rotation_report` to regenerate the plots and tables.

```sh
source .venv-qualification/bin/activate
for sensor in hg1700ag58 ICM-42688-P
do
    python -m qualification.rotation_flight "artifacts/rot80-$sensor" \
        --profile "$sensor" --workers 4
    python -m qualification.rotation_report "artifacts/rot80-$sensor"
done
```

Open `comparison.png` for the summary or `rotation.pdf` for all pages.
The report shades time below the gate. Its 60-second bins use elapsed
time for state errors and per-observation means for NIS. Missing fixes
leave gaps. `scores.json` gives whole flight, above/below gate and phase
statistics. Each 3×3 mean posterior covariance uses body coordinates in
deg² or (deg/s)². Predicted RMS is the square root of its trace. Coverage
is time inside the 95% Gaussian ellipsoid. For these three-component
errors and innovations the reference NEES and NIS means are 3.

### Generate a combined flight report

Use `flight_plots` to put the navigation IMM and the rotation study in
one PDF. The first rotation directory must match the first navigation
trace's seed, sensor, cadence, tracker conditions and flight trajectory.
Additional rotation directories must use distinct seeds with the same
truth, observation schedule and noise settings. For a single seed omit
the two additional captures and their `--rotation` flags, and use only
seed 81889 in the navigation loop and input paths. The example uses Bash
or Zsh brace expansion.

```sh
# After the rotation_flight loop above, with the qualification environment active
for sensor in hg1700ag58 ICM-42688-P
do
    for seed in 81890 81891
    do
        python -m qualification.rotation_flight \
            "artifacts/rot80-$sensor-$seed" \
            --profile "$sensor" --seed "$seed" --workers 4
    done
    for seed in 81889 81890 81891
    do
        trace="artifacts/flight80/$seed-$sensor-10-standard.npz"
        python -m qualification.friendship_bank \
            --profile "$sensor" --seed "$seed" --hz 10 --powered --lifting \
            --inflation-s 5 --canopy-stress combined \
            --blind --early-entry --entry-models both --profile-noise \
            --adaptive-intervals --estimate-inflation --coupled-canopy \
            --canopy-noise 1e-5 --canopy-force-floor 0.003 --trace "$trace"
    done
    python -m qualification.flight_plots \
        artifacts/flight80/818{89,90,91}-"$sensor"-10-standard.npz \
        --rotation "artifacts/rot80-$sensor" \
        --rotation "artifacts/rot80-$sensor-81890" \
        --rotation "artifacts/rot80-$sensor-81891" \
        --output "artifacts/flight80/$sensor"
done
```

Rerun only the last command for each sensor to rebuild from saved data.
In `flight.pdf`, page 2 and `navigation.json` describe the first joint
flight. The next page and `navigation-seeds.json` show each navigation
seed including the 60-second windows around its first star fix. The
navigation rate compares the bias-corrected block rotation
with the true rotation over that same block, divided by elapsed time.
Older traces without block increments omit this measurement. The rotation
appendix uses individual IMU intervals and separate attitude filters.

In `rotation/scores.json`, `predictors` describes the first rotation seed,
`additional_predictors_by_seed` holds the others, and `calibration` combines
all seeds with equal weight. RMS is pooled in squared units. The
calibration page separates phases, observed and predicted rate RMS,
NEES, NIS and 95% rate coverage. The first-fix page compares up to 60 s
immediately before and after tracker acquisition. For rotation-only
reports pass one `--additional DIRECTORY` per extra seed to
`qualification.rotation_report`.

Across these three simulated seeds, angular acceleration gave the lowest
interval rate RMS for both IMUs. Its mean rate NEES was 1.97 on HG1700
and 15.13 on ICM. For ICM seed 81891, attitude RMS fell from 158.47°
to 9.06° across the first-fix windows, with rate NEES about 4,957 in
the recovery window. On the same seed the joint navigation IMM achieved
1.19° and 0.19° in the corresponding windows. This outlier changes the
interpretation of the single-seed result. Inspect tracker acquisition
before tuning a global noise multiplier. This study tests three sensor
realizations on one synthetic trajectory.

### Compare angular predictors in coupled navigation

Add `--coupled` to `rotation_flight` to propagate a joint inertial state
at every IMU sample. Each of four independent EKFs gets the same measured
body force, gyro, GPS position and velocity, and gated star observations.
The gyro drives the baseline directly. Each latent law conditions on the
same integrated angle exactly once. Gravity uses the estimated midpoint
position, with gravity held fixed for the local linearization. Accelerometer
increment noise retains its correlation with bias innovations. The profile
model assumes independent accelerometer and gyro channels.

The four filters share a strapdown translation model so the angular law
is the controlled variable. The navigation IMM in the first part of the
flight PDF still uses gyro control and competing translation models.
Its block cadence can shift fix times relative to this sample-rate study.

With the qualification environment active, choose a fresh output directory.
The movie step requires FFmpeg with libx264 on PATH. The PDF and JSON
steps work without FFmpeg.

```sh
sensor=ICM-42688-P
root="artifacts/coupled-$sensor"
for seed in 81889 81890 81891
do
    python -m qualification.rotation_flight "$root/$seed" --coupled \
        --profile "$sensor" --seed "$seed" --workers 4
done
python -m qualification.rotation_report "$root/81889" \
    --additional "$root/81890" --additional "$root/81891"
python -m qualification.flight_movie "$root/81891" --predictor angular-acceleration
```

Use `hg1700ag58` for the second sensor. To include these pages in the
combined report above, point its three `--rotation` arguments at the three
coupled directories in seed order. Keep each ensemble entirely coupled
or entirely rotation-only. Each coupled seed adds a page of position and
velocity errors against predicted RMS and the displacement caused by
each star update after any same-epoch GPS correction. The JSON field
`navigation_by_seed` also reports velocity corrections, marginal covariance,
NEES and 95% coverage. Corrections measure the change in estimate, which
can move either toward or away from truth.

The MP4 shows the inertial trajectory and active body-to-world XYZ axes
at recorded sample times. Solid teal shows truth and dashed gold shows the
estimate. The charts compare error magnitude and the square root of the
covariance trace. Each phase gets six seconds of playback. Read the mission
clock for elapsed time. Fast motions can alias during time compression.

In the three-seed 10 Hz synthetic study with the 80 km gate, changing the
angular predictor changed full-flight position RMS by less than 0.001 m
within each seed. For ICM seed 81891, the angular-acceleration filter's
attitude RMS was 1.74° before and 0.20° after the first star fix using the
same 60 s windows as the rotation-only study. Its pooled ICM attitude NEES
was 2.92 above the gate and 19.41 below it, reaching 30.41 under canopy
(reference 3). Check phase-specific calibration before drawing conclusions
from the full-flight average. Three seeds on one trajectory provide limited
evidence about other motion or outage scenarios.

## Flight qualification checklist

Start with gyro-driven coupled navigation. Compare the joint IMM if position
accuracy matters more than velocity accuracy. For missing gyro samples,
compare constant-rate prediction with holding the last reading.

After [setup](#everyday-development), run from the repository root in Bash.
Use a fresh output directory per profile and configuration. Repeat with
`sensor=hg1700ag58`. If you already have calibrated captures from
[filter selection](#select-a-filter-on-identical-sensor-data), set `root`
to their parent and skip the loop.

```sh
source .venv-qualification/bin/activate
sensor=ICM-42688-P
root="artifacts/review-input/$sensor"
for seed in 81889 81890 81891
do
    python -m qualification.rotation_flight "$root/$seed" \
        --coupled --correct-gain \
        --profile "$sensor" --seed "$seed" --workers 4
done
python -m qualification.flight_review "$root/81889" \
  "$root/81890" "$root/81891" \
    --output "artifacts/review/$sensor" --trials 32 --workers 3
```

Open `review.pdf` for full flights and fault comparisons, then
`benchmark.pdf` for cost and accuracy by event. Append `--report-only`
to the last command to rebuild the review from the same captures and
saved results, including the existing alignment and benchmark plots.
The full run is expensive. For a smoke test run
`python -m pytest -q qualification/tests/test_flight_closeout.py`.

| Evidence | What to inspect |
|---|---|
| `joint.json` and per-seed NPZ | Time-weighted RMS, attitude NEES and posterior mode probabilities. The three pairs use measured force with maneuvering or rigid-body rates, and central gravity with rigid-body rates. Switching uses a fixed 10 Hz transition matrix without flight phase inputs. |
| Per-seed JSON | Matched clean and disturbed peaks for 1–60 s gyro loss, 10–300 s aiding loss, clipping, bias, timing and outlier cases. Recovery begins at the first of 20 consecutive samples below 1° and 10 m. Null means no such run within 30 s. Stale and duplicate fixes deliberately exercise naive handling. |
| `alignment.json` | 32 paired 230 s launches with standard initialization, external two-vector alignment and GPS denial. Compare the minute before acquisition with the individual epochs bracketing the first fix. The 95% bounds use independent launches at one epoch. Time samples are correlated. |
| `stability.json` | Local sensitivity spectra in prior standard deviations, four numerical stress cases across eight methods and a repeated position update against analytic variance. The open-loop sensitivities omit process noise. The tiny-step test retains the original sensor schedule solely to stress arithmetic. |
| `benchmark.json` | Paired event windows on the first three flight events studied below. Repeat on an idle target machine for timing decisions. |

These flights vary sensor realizations on one synthetic trajectory, with
known gain correction and an 80 km tracker gate. The joint bank is separate
from the larger entry and canopy bank. It approximates accelerometer noise
as isotropic and omits its correlation with bias innovations. The gyro
control retains those correlations. Differences therefore reflect both the
model choice and the noise treatment. The shorter launch ensemble cannot
establish whole-flight consistency.

### Select a filter on identical sensor data

Use the coupled captures above for matched accuracy, stability and speed
comparisons. `--from-capture` copies the original `sensors.npz` verbatim.
It keeps the IMU, GPS, tracker, timestamps, flight truth and seed together.
Pass a fresh output directory. The commands below reuse the three existing
ICM captures. Repeat with `sensor=hg1700ag58` after generating its captures.

```sh
sensor=ICM-42688-P
raw="artifacts/coupled-$sensor"
out="artifacts/selection-$sensor"
for seed in 81889 81890 81891
do
    python -m qualification.rotation_flight "$out/$seed" --workers 4 \
        --from-capture "$raw/$seed/sensors.npz" --correct-gain
done
python -m qualification.rotation_report "$out/81889" \
    --additional "$out/81890" --additional "$out/81891"
python -m qualification.flight_benchmark "$out/81889" \
  "$out/81890" "$out/81891" \
    --output "$out"
```

- `81889/rotation.pdf` and `81889/scores.json` cover the full mission. The
  new `coupling.png` page rotates one common force reading through the
  estimated and true orientations at the **start** of each interval.
  Multiplying the difference by Δt isolates its single-step velocity
  effect. The bottom panel shows actual posterior velocity error and the
  correction from each star fix. Integrated errors also depend on bias,
  gravity, previous corrections and other sensor errors.
- `benchmark.pdf` compares three short windows with one page each for first
  tracker acquisition, entry and deployment. `benchmark.json` retains each
  seed, window, event interval and method separately. Add capture directories
  with distinct noise seeds for more Monte Carlo trials. Each profile gets
  its own report. Use the same machine and BLAS settings with minimal other
  load for timing comparisons.
- Omit `--correct-gain` for raw controls. Existing coupled captures without
  checkpoints can be replayed through `--from-capture` to add them. The
  correction divides each input by its known profile gain and transforms
  the corresponding bias prior and joint noise covariance. This assumes a
  known factory calibration. It does not estimate gains online or remove
  sensor nonlinearity. The 0.5% nominal gain error in both ICM channels
  makes this a useful sensitivity study. HG1700 has zero nominal gain error.

#### Benchmark controls

Each window starts from the last saved gyro-driven navigation posterior at
least about five seconds before the event. Checkpoints precede every 100th
sample starting at index zero. The benchmark runs to ten seconds after the
event. It uses flight events only to select windows and loss schedules.
Latent states start with zero means and variance 0.01 per extra axis. The
independent variant drops the prior cross-block and suppresses subsequent
cross-updates. It keeps attitude in the acceleration calculation.

Every method sees identical inputs within a seed. A second pass withholds
gyro samples from two seconds before the event until one second after it.
The control methods hold the last reading and retain nominal noise. Latent
laws propagate without consuming a gyro observation during the outage.
The two event columns score exactly the same timestamps. This tests short
interruptions with other aiding unchanged. There is no tuning by phase.

| Comparison | What varies |
|---|---|
| EKF, CKF, UKF | Prediction rule with common local measurement updates |
| Covariance and root | Representation retained between steps, including corrections |
| Full CKF and Davis hybrid | 15 sampled axes versus six attitude and accelerometer-bias axes, with linearized gyro propagation |
| Single EKF and IMM | One nominal model versus nominal and 10× accelerometer standard deviation, with per-step switching probabilities 0.02 into rough and 0.18 back |
| Gyro and latent rates | Held gyro versus constant rate, angular acceleration and torque-free rigid body |
| Coupled and independent | Keep or remove covariance between position, velocity, accelerometer bias and the attitude/gyro-bias group |

For comparability across public predictors, the timed windows use isotropic
per-channel noise from the mean profile variance, omitting increment/bias
noise correlation. Full-flight scoring retains that correlation. The two-mode
noise IMM here is separate from the mission's vehicle model bank. The
independent case measures the local effect of suppressing cross-covariance
after a common coupled history.

Timing includes prediction, model construction, available corrections and
IMM mixing and fusion. It excludes checkpoint loading, noise lookup, initial
factorization, truth scoring and covariance reconstruction for diagnostics.
The table uses medians across seeds for each timing percentile, equal-seed
RMS for errors and mean attitude NEES. Each posterior must pass Cholesky.
Minimum correlation eigenvalue and maximum covariance asymmetry describe
returned matrices. A successful run cannot establish stability under more
extreme conditioning.

#### What the three seeds showed

With known gain correction, the angular-acceleration ICM canopy attitude
NEES fell from 30.41 to 2.66 and attitude RMS from 1.28° to 1.10°. In the
minute before first acquisition, NEES remained 6.58 (reference 3). The
correction improved calibration overall but did not improve every phase.

On this trajectory the EKF gave similar window accuracy to the more
expensive sigma-point predictors. Latent dynamics did not consistently
improve the three-second gaps. The effect of cross-covariance varied by
window. Use the per-seed records to investigate changes before selecting a
different default. These three sensor draws share one synthetic trajectory.

### Matched replay

The default study uses seed 81889, 10 Hz, two-stage ascent, one orbit,
retrofire, lifting entry, five seconds of canopy inflation and combined
canopy disturbances. `sensors.npz` holds the raw IMU rates, Hamilton wxyz
tracker observations and independent truth. All predictors start from
the same attitude and gyro bias prior. They process 76,596 intervals and
3,368 star fixes without resets. The first fix arrives at 166 s. There
are about 729 seconds without stars at the end of the flight.

This experiment isolates rotation. It holds translation fixed in the
filter and withholds position, velocity and specific-force corrections.
It exercises the public angular laws independently throughout the same
flight. The navigation IMM below continues to use gyro control and its
usual translational observations. Its scheduled observations fall on
navigation block boundaries, giving 3,367 star fixes in this scenario.

The gyro control uses bias-corrected increments. The latent filters
condition on each measured delta angle once, including process noise
shared with the endpoint rate. All four interval estimates are scored
against the true relative rotation vector divided by elapsed time before
any endpoint star correction. Endpoint rates are scored after correction
against the simulator's instantaneous body rate. The gyro control has
no endpoint rate state or gyro innovation. Those fields are null.

Constant rate and torque-free rigid body use angular acceleration
spectral density 1e-5 rad²/s³. The rigid body uses fixed principal moments
of 620, 850 and 740 kg m² throughout, without guidance commands or true
applied torque. Constant angular acceleration uses jerk density 1e-4
rad²/s⁵. These fixed hypotheses are deliberately imperfect during staging,
control maneuvers and parachute opening.

| IMU | Predictor | Attitude RMS ° | Interval RMS °/s | Endpoint RMS °/s | Rate NEES | Gyro NIS |
|---|---|---:|---:|---:|---:|---:|
| HG1700 | Gyro | 0.404 | 0.01144 | — | — | — |
| HG1700 | Constant rate | 0.404 | 0.01122 | 0.01659 | 0.27 | 0.34 |
| HG1700 | Angular acceleration | 0.404 | 0.01050 | 0.01598 | 1.97 | 1.45 |
| HG1700 | Rigid body | 0.404 | 0.01122 | 0.01659 | 0.27 | 0.34 |
| ICM | Gyro | 4.000 | 0.04263 | — | — | — |
| ICM | Constant rate | 3.954 | 0.04192 | 0.04434 | 0.46 | 0.45 |
| ICM | Angular acceleration | 3.971 | 0.04177 | 0.04410 | 2.10 | 1.63 |
| ICM | Rigid body | 5.624 | 0.05890 | 0.06064 | 0.47 | 0.45 |

The lowest rate RMS came from the acceleration law for this seed. Low
rate NEES and gyro NIS indicate conservative uncertainty on average.
A single correlated flight cannot establish calibration across sensors
or maneuvers. Check phase scores before changing noise strengths.

## Inspect the joint navigation filter

The synthetic powered flight runs a gyro-driven multiplicative error-state
filter inside each IMM mode. Its common error coordinates are world position
and velocity, local body angle, accelerometer bias and gyro bias. A Hamilton
wxyz quaternion maps body to world. Mode-specific parameters augment that
state. The joint scores marginalize them out. The latent-rate
[angular models](../packages/quatops-estimation/docs/angular.md#estimate-body-rates-through-gyro-outages)
are tested separately above. These navigation flights use gyro increments.

The historical Friendship IMU, canopy and sensitivity tables below used
unrestricted altitude. Pass `--star-min-altitude-m 0` to reproduce those
controls or to rescore archives captured before the threshold was saved.
With the new 80 km gate, matched 10 Hz navigation runs at seed 81889
gave attitude RMS of 0.117° (HG1700) and 0.513° (ICM-42688-P). Attitude
NEES averaged 3.03 and 2.79 respectively. Tracker NIS averaged 3.03 for
both. Use the sensitivity commands below with their default gate for
these results.

Ascent integrates specific force with gravity. After ascent, motion models
predict translation and the IMU supplies force evidence with shared noise
accounted for. A tracker gap removes attitude fixes. The unaided case
also removes external position and velocity fixes. Both retain the IMU
and dynamics. Neither is a gyro failure or pure inertial dead reckoning.

After setup, run from the repository root in fresh output directories.
Use fewer workers on machines with limited memory. Add `--score-only` to
either sensitivity command to validate and reuse existing traces.

```sh
source .venv-qualification/bin/activate
mkdir -p artifacts
python -m qualification.imu_sensitivity artifacts/imu-grid --workers 4 > artifacts/imu-grid.json
python -m qualification.imu_sensitivity artifacts/imu-calibrated \
  --matched-consumer --workers 4 > artifacts/imu-calibrated.json
python -m qualification.navigation_scores artifacts/imu-grid/*.npz
python -m qualification.flight_plots \
  artifacts/imu-calibrated/81889-ICM-42688-P-10-tracker-gap.npz \
  --output artifacts/imu-calibrated/plots
```

The 18-run grid holds HG1700AG58 calibration fixed, including the initial
bias prior and preintegration noise. The six additional runs change only
the consumer sensor calibration. All use one orbit, lifting entry, five
seconds of canopy inflation and combined disturbances. A single seed
(81889) illustrates sensitivity. Changing cadence changes the IMU noise
realization. Repeat with independent seeds before comparing sample rates.

| Sensor and calibration | Hz | Standard | Tracker gap | Unaided |
|---|---:|---:|---:|---:|
| Ideal with HG1700 | 10 | 0.080° | 0.099° | 0.099° |
| Ideal with HG1700 | 20 | 0.080° | 0.099° | 0.099° |
| HG1700AG58 matched | 10 | 0.076° | 0.111° | 0.111° |
| HG1700AG58 matched | 20 | 0.095° | 0.147° | 0.147° |
| ICM-42688-P with HG1700 | 10 | 1.062° | 2.297° | 2.297° |
| ICM-42688-P with HG1700 | 20 | 0.871° | 2.740° | 2.740° |
| ICM-42688-P matched | 10 | 0.180° | 1.734° | 1.730° |
| ICM-42688-P matched | 20 | 0.165° | 1.366° | 1.363° |

Values are attitude vector RMS over entry block endpoints in [600, 900) s.
The standard tracker interruption ends at 630 s. Extended outages end at
900 s. Standard aiding still includes noisy external measurements even for
an ideal IMU. During this window, 10 Hz HG1700 position RMS grew from
1.01 m to 10.84 m without external fixes.

Each JSON navigation report includes the flight, phases and entry window.
RMS, NEES and upper 95% chi-square coverage use elapsed time. NIS is per
available measurement and is null without observations. Reference means
are 15 for joint NEES, 6 for position and velocity, and 3 for attitude.
IMU acceleration error uses reconstructed net world acceleration. Prediction
error uses the prior velocity change per second. The integration plot shows
per-block increments and process uncertainty before updates. New traces save
`delta_rotation_wxyz`, start-frame `delta_velocity` and `delta_position`,
and `integration_variance` in navigation error order. Displacement and
variance require profile noise. Older archives omit the integration page.

### Compare entry eligibility

```sh
python -m qualification.canopy_ensemble artifacts/entry-control --seed 129 \
  --blocks 8 --case combined --stratified-canopy --coupled-canopy \
  --workers 4 > artifacts/entry-control.json
python -m qualification.canopy_ensemble artifacts/early-entry --seed 129 \
  --blocks 8 --case combined --stratified-canopy --coupled-canopy --workers 4 \
  --early-entry > artifacts/early-entry.json
```

The control admits atmospheric models below 150 km. With `--early-entry`,
a descending two-body estimate that crosses that radius can also admit
CSAC and CVAC alongside coast after burn priority clears. This uses the
estimated state alone. On eight matched flights the average of time-weighted
entry NEES fell from 42.46 to 15.05. Coverage rose from 62.6% to 89.8%.
Worst joint NEES fell from 416.1 to 172.5. Velocity RMS rose slightly from
0.153 to 0.154 m/s. The gate remains opt-in because later entry spikes
persist. Correlated time samples and IMM mixtures limit interpretation of
chi-square reference levels.

## Check tracker calibration

After the quick setup above, run the [paired comparison](attitude_ensemble.py).

```sh
.venv-qualification/bin/python -m qualification.attitude_ensemble \
  --seed 41 --trials 64
```

Use `--first-trial 7 --trials 1` to replay trial 7. The four predictors
share an EKF tracker update. Every attitude axis is nonlinear here, so
hybrid uses the full CKF cloud. The rate counts trials in which any posterior
body-angle component exceeds 0.1 rad. Median milliseconds cover prediction and
update calls for one history. See [custom trials](../packages/quatops-estimation/docs/verification.md#compare-filter-rules)
to use your own model and limits.

The [paired attitude test](tests/test_attitude_replay.py) uses 64 independent
24-step histories with SciPy rotations as truth. Each pair shares initial
error and tracker readings. Only the assumed tracker standard deviation
changes, from 0.01 rad to one third of that value. The test compares terminal
NEES and terminal NIS separately with the 95% chi-square reference range for
64 independent three-dimensional errors. The optimistic model should exceed
the upper bound. This fixed-seed regression covers constant body rate and
independent tracker noise. Use the IMU studies below for bias and drift.

## Orientation acquisition and recovery

Run [orientation stress](orientation_stress.py) after the quick setup. Each
JSON line describes one condition. Repeat any selector to include more cases.

```sh
.venv-qualification/bin/python -m qualification.orientation_stress \
  --case start --angle 180 --trials 2
.venv-qualification/bin/python -m qualification.orientation_stress \
  --trials 8 > orientation.jsonl
.venv-qualification/bin/python -m qualification.orientation_stress \
  --algorithm ekf --trials 64 > acquisition.jsonl
```

The six-state MEKF tracks Hamilton body-to-world attitude and constant gyro
bias. Each trial index reuses its random SciPy starting rotation, isotropic
error axis, bias and sensor noise across all conditions. Four seconds of
held coning rates include two axial reversals. A 20 Hz gyro has 0.01 rad/s
sample noise and 0.02 rad/s initial bias uncertainty per axis. A 10 Hz
absolute tracker has 0.005 rad noise per axis and one 0.8 rad spike at
0.4 s. Initial angle uncertainty stays at 0.02 rad per axis even for a
half-turn error. The outage cases lose tracker fixes from 0.6 through 2.0 s.
Only `clipped` limits gyro components to ±1.5 rad/s during that gap.

Compare the standard 16.27 NIS gate with a study-only realignment.
After three consecutive rejected fixes, a fourth fix can initialize
attitude once. Each adjacent pair must agree to 0.04 rad after gyro
propagation. A gap or disagreement breaks the chain. The new fix supplies
the attitude and its covariance once. The bias marginal survives and the
old cross-covariance is discarded. A persistent, internally consistent
tracker fault could fool this check. The installed filter never resets itself.

Settling requires a continuous second of sampled geodesic error below 1°,
timed from the first available fix at startup or resumption. The median
excludes failures. Lockout counts trials without an accepted ordinary
update from that point onward. Terminal scores use joint six-state NEES,
pre-gate tracker NIS and RMS error norms. Treat these as diagnostics during
deliberate mismatch and gating. No translation or gravity observation
contributes to recovery.

### Seed 2027 results

Full-covariance EKF, 64 paired trials per row. The grouped angles each
gave the same counts and rounded realigned error.

| Condition | Gated settled | Realigned settled | Resets | Realigned terminal RMSE |
|---|---:|---:|---:|---:|
| 0° | 64 | 64 | 0 | 0.194° |
| 5° | 63 | 64 | 6 | 0.194° |
| 15°, 45°, 90°, 135°, 179.9°, 180° | 0 | 64 | 64 | 0.195° |
| Tracker outage | 64 | 64 | 1 | 0.210° |
| Outage with clipped gyro | 0 | 64 | 64 | 0.226° |

The ordinary outage shows that the heuristic can reset unnecessarily.
In the eight-trial comparison, EKF, CKF and UKF in full and square-root
form all settled in every condition with realignment enabled. These runs
share the first eight histories of the longer study. The MEKF has no
separate Davis hybrid rule. This experiment assumes an absolute tracker
and does not establish unaided global acquisition.

## Vector-only acquisition and drift

After the quick setup, run the [vector study](vector_stress.py) and
[coupled navigation study](coupled_stress.py) from the repository root.
Each emits one JSON record per condition. Trial indices share sensor draws
across conditions within each study. The short regression suite runs in CI.

```sh
.venv-qualification/bin/python -m pytest -q qualification/tests/test_reconstruction.py
.venv-qualification/bin/python -m qualification.vector_stress \
  --seed 2027 --trials 32
.venv-qualification/bin/python -m qualification.vector_stress \
  --case drift --drift-s 3600 --trials 4
.venv-qualification/bin/python -m qualification.coupled_stress \
  --seed 2027 --trials 32
```

Start from a random SciPy rotation. A static accelerometer sees world up
(9.81 m/s²) in body axes and an independent field sensor sees a nonparallel
unit reference. Hamilton `align_vectors` fits body to world with inverse
variance weights (0.04 m/s² and 0.01 field units per axis). Initial RMS
angle error was 0.974° over 32 trials. The initial covariance uses a fixed
0.02 rad per axis. This study does not calibrate the alignment covariance.

The six-state MEKF turns at varying rates with 10 Hz noisy gyro input and
bias walk. After two seconds of vector tracking, apply a five-second
disturbance or withhold both references for the requested drift interval.
Score recovery over the next five seconds. Eleven consecutive samples
below 1° span a full second. Median time excludes failures. The angular
errors below are RMS at the last disturbed epoch and at the final epoch.

| Condition | End of disturbance, baseline / protected | Final, protected | Recovered, baseline / protected |
|---|---:|---:|---:|
| Clean | 0.21° / 0.21° | 0.18° | 32 / 32 |
| World acceleration (4, −2, 0) m/s² | 25.56° / 0.64° | 0.18° | 1 / 32 |
| Field rotated 60° around vertical | 72.12° / 0.80° | 0.18° | 0 / 32 |
| Both disturbances | 56.94° / 1.69° | 0.18° | 0 / 32 |
| Persistent false tracker heading | 65.37° / 1.69° | 0.14° | 0 / 32 |
| Five minutes gyro only | 56.81° / 56.81° | 0.24° | 25 / 32 |

Protection depends on the available evidence. These are experimental
policies in the simulation. The installed filter retains its existing defaults.

- During vector tracking, compare independent 16.27 NIS gates with
  unconditional fusion. The rotated field retains its magnitude.
- In the tracker case, switch to absolute fixes after startup. A fixed
  60° world yaw offset preserves relative body rotations. Compare trusting
  each fix with requiring agreement within 0.08 rad of a fresh, independent
  two-vector fit. The check excluded all 1,600 faulty fixes and admitted
  all 1,600 subsequent clean ones. This assumes reliable reference vectors.
  Acceleration or correlated field errors can defeat that assumption.
- After an outage, compare ordinary vector updates with reinitialization
  from two consecutive vector fits agreeing within 0.08 rad after gyro
  propagation. Keep the bias marginal, discard stale cross-correlation
  and use the second fit once. The median protected recovery took 1.2 s.
  In four separate hour-long replays both policies recovered in every
  run, even though the worst sampled angle approached 180°. The angle
  can wrap during drift. Final error alone misses those excursions.

## Coupled attitude and acceleration reconstruction

The 15-state ESKF starts from the same static alignment procedure.
An independent SciPy trajectory turns for 12 seconds, reverses its
horizontal acceleration at 6 s and varies vertical and lateral acceleration.
`imu-error-model` supplies noisy biased IMU increments at 20 Hz.
GPS position arrives at 2 Hz and the absolute tracker at 5 Hz. The GPS
gap and optional 60° tracker offset both cover (4, 8] seconds.

Use `SpecificForce.acceleration` with the estimated attitude and bias
at the **start** of each IMU interval. Include world gravity once.
The moving accelerometer drives translation and cannot also serve as
an independent gravity fix. Score position, velocity and attitude at
interval end after available updates. Errors are whole-trajectory RMS
vector norms over 32 paired histories with seed 2027.

| Aiding | Attitude | World acceleration | Velocity | Position |
|---|---:|---:|---:|---:|
| Clean | 0.253° | 0.136 m/s² | 0.122 m/s | 0.227 m |
| GPS gap | 0.253° | 0.138 m/s² | 0.153 m/s | 0.398 m |
| Gap and unchecked tracker fault | 30.683° | 2.600 m/s² | 3.935 m/s | 8.502 m |
| Gap and tracker NIS gate | 0.305° | 0.140 m/s² | 0.165 m/s | 0.417 m |

The 16.27 tracker gate rejected all 640 false fixes and accepted all
640 clean fixes after the gap. The diagnostic
`acceleration_true_attitude_m_s2` substitutes truth rotation only in scoring
and keeps the estimated bias. With unchecked faults the error was still
0.622 m/s², so correcting rotation alone cannot undo bias estimation errors.
These synthetic cases cover a well-initialized filter under a large abrupt
fault. Slowly drifting faults and simultaneous loss of trusted references
remain separate qualification questions.

### Packaged IMU profiles

Use the simulator's catalog directly. Omitting the profile preserves the
synthetic baseline above. After quick setup, run from the repository root.

```sh
.venv-qualification/bin/python -m qualification.coupled_stress --list-profiles
.venv-qualification/bin/python -m qualification.coupled_stress \
  --profile ideal --profile hg9900 --case gated
.venv-qualification/bin/python -m qualification.coupled_stress \
  --all-profiles --trials 4 --seed 2027
.venv-qualification/bin/python -m qualification.coupled_stress \
  --all-profiles --native-rate --case gated --trials 1
```

Each JSON line identifies the simulator version, packaged resource, nominal
sample period and actual IMU frequency. The 20 Hz default compares profiles
at equal bandwidth. Native mode subdivides each held 50 ms motion interval
at the profile rate, allowing for rounded periods in the YAML. GPS, tracker,
outage and reversal times stay fixed. RMS includes every IMU sample.
Higher sampling rates change per-sample white noise and random draws.

Only the moving IMU changes. The independent static alignment samples,
external aids and estimator assumptions stay fixed. The filter scales its
assumed white noise with the actual timestep. This tests sensitivity to
model mismatch. Even the ideal IMU has initial estimate and aiding errors.
Decode both channel and global output multipliers before using SI rates.
Keep physical distortions, biases and noise. No temperature history is supplied.

Gated results at 20 Hz, seed 2027, four trials per profile. The five
profiles with nonzero nonlinearity changed after the full-scale fix.
The other ten profiles reproduced their 0.1.3 scores exactly. All rejected
the 80 false fixes per profile. Check the number of good fixes admitted
afterward to distinguish rejection from lockout.

| Profile | Attitude RMS 0.1.4 | Acceleration RMS 0.1.4 (m/s²) | Good fixes 0.1.3 → 0.1.4 (of 80) |
|---|---:|---:|---:|
| ideal | 0.275° | 0.061 | 80 → 80 |
| ADIS16470 | 0.371° | 0.076 | 1 → 80 |
| ICM-42688-P | 0.521° | 0.202 | 12 → 79 |
| hg1700ag71 | 0.277° | 0.064 | 76 → 80 |
| iphone_like | 0.489° | 0.115 | 10 → 79 |
| sbg_pulse_40 | 0.323° | 0.066 | 80 → 80 |
| human | 5.759° | 1.142 | 0 → 0 |

In a separate stationary ADIS16470 diagnostic with seed 1, identity
attitude and one 50 ms interval at 9.81 m/s² along Z, decoded Z
acceleration changed from 24.01 m/s² in 0.1.3 to 9.83 m/s² in 0.1.4.
The simulator now normalizes signal magnitude by the measurement range.
Use the packaged coefficients unchanged.

In the single native-rate gated replay per profile, all profiles except
`human` accepted all 20 clean fixes after the fault. The `human` profile
accepted none under this fixed tuning. These are synthetic comparisons
with limited trial counts and do not establish hardware performance.

## Debug one trial

From the repository root, the fusion command creates the editable environment
if needed and reuses it on later runs. Setup messages go to stderr so a
redirected JSON report stays readable.

```sh
python3.12 -m scripts.ci fusion --scenario fault --method imm --seed 47 \
  --trial 7 --table
```

Check the outage from 0.6 to 1.2 seconds, then the GPS spike at 1.5 s.
For each active mode the line shows the sensor, gate decision, normalized
innovation squared (NIS), and probability before and after correction.
Both modes should reject the spike. Check the next GPS fix at 2.0 s to see
whether aiding resumes. The reported errors use simulated truth after all
updates at that time. They are unavailable to the estimator.

To compare a change with a reference method, repeat the selectors.

```sh
python3.12 -m scripts.ci fusion --scenario wide --scenario aligned \
  --method ekf --method hybrid --seed 47 --trials 8 --table
```

The table prints a replay command for the largest **terminal** position
error in each batch. A numerical failure includes the command for the
failing trial. Trial numbers start at zero and select the same random stream
regardless of batch size or method order. `--trial` runs just that stream
and records every epoch. Omit `--table` for JSON, including `worst_position`
and the single-trial `trace`. Compare timings only with tracing disabled.

In Python use `compare(trials=1, first_trial=7, trace=True, seed=47,
scenarios=[Scenario.FAULT], methods=["imm"])` from `qualification.fusion`.
For custom applications, [observe the mode updates](../packages/quatops-estimation/docs/mixture.md#mix-models-in-a-common-space)
directly. No simulator dependency is needed to collect those events.

## Paired sensor replay

```sh
python3.12 -m scripts.ci fusion --trials 5 --table
python3.12 -m scripts.ci fusion --trials 100 --seed 2027 > fusion.json
```

The [study](fusion.py) generates one two-second history per independent
trial and reuses it across all methods and both scenarios. JSON includes
the seed, sample count, software versions and per-method results. Timings
include prediction, updates, diagnostics and final mixing. They exclude
data generation. Compare timing only under similar machine loads.

- Truth has constant world acceleration and body rate. SciPy supplies the
  orientation. `imu-error-model` supplies turn-on biases, drift and noisy
  10 Hz IMU increments. GPS runs at 2 Hz and a star tracker at 5 Hz.
  At simultaneous epochs GPS is processed first.
- All five runs use the generic bank. Single modes use EKF, CKF, UKF or
  Davis hybrid prediction with shared linear observation updates. Hybrid
  samples local angle and gyro bias. At fixed rotation and rate, position,
  velocity and accelerometer bias enter affinely. The IMM combines two
  EKFs with nominal and fourfold process covariance. Its transition rows
  are (0.98, 0.02) and (0.18, 0.82), initially weighted 0.9 and 0.1.
- The clean replay has no gating. The fault replay removes external
  observations from 0.6 through 1.2 seconds inclusive and adds 10 m to
  GPS x at 1.5 seconds. The gate is 16.27 for each three-axis innovation.
  Each fault trial presents one spike and eight valid observations. A
  rejection means all active modes discarded the observation.
- Compare final 15-coordinate NEES to 15 and each final pre-update NIS to 3.
  The IMM uses a moment-matched prior for scoring. The reported 95%
  reference intervals use one terminal sample per trial. Treat them as
  diagnostics, especially after gating or mixture reduction. Replicate
  excursions with independent seeds. CI checks deterministic replay,
  covariance factorization, the conditional map and spike rejection.
- Compare position RMSE with the predicted RMS position uncertainty
  (square root of mean covariance trace). Attitude RMSE is the norm of
  the body-local rotation error in radians. Synthetic data tests the
  stated model assumptions. It does not establish field performance.

### Nonlinear stress replay

Use the same command with `--stress` to run seven additional cases instead
of the clean and fault pair. The smoke test uses one trial. Use more trials
and independent seeds before comparing methods.

```sh
python3.12 -m scripts.ci fusion --stress --trials 1 --table
python3.12 -m scripts.ci fusion --stress --trials 32 --seed 2027 > stress-2027.json
python3.12 -m scripts.ci fusion --stress --trials 32 --seed 47 > stress-47.json
```

Each trial resets the same independent IMU, initial-state, GPS and tracker
random streams across cases. Every method gets the same replay. The fifth
stream supplies only the aligned case's independent startup reading.

| Scenario | Change from the clean replay | What to inspect |
|---|---|---|
| `maneuver` | Four half-second segments with reversing acceleration and noncommuting body rates up to 4.12 rad/s | Position, local attitude error and NEES during a fast change of direction |
| `overconfident` | Add 45° of body roll error while retaining a 0.02 rad prior standard deviation | Tracker lockout when the innovation gate rejects valid fixes |
| `wide` | Same error, increase initial roll standard deviation to 0.35 rad | Whether attitude recovery also restores position and consistency |
| `aligned` | Initialize from an independent noisy star-tracker reading at time zero with matching covariance | Startup reference with a calibrated prior |
| `scale` | Multiply all measured acceleration components by 1.05, including the gravity response, without informing the estimator | Persistent calibration mismatch and underestimated uncertainty |
| `thin` | Scale vertical position error and its standard deviation by 10⁻⁷, starting at a covariance condition number of 10¹⁴ | Numerical stability with a nearly singular prior |
| `outage` | Six seconds with both aids absent from 0.6 through 4.5 s | Position drift after four seconds without aiding and recovery by 6 s |

Only the three startup cases apply the 16.27 gate in the stress suite.
`no_tracker_trials` counts runs with no accepted tracker update after
startup. `outage_end_rmse_m` is measured at the final missing epoch.
`worst_condition` is the maximum 2-norm condition number of the initial
and end-of-epoch fused covariances in the chosen units. Changing units can
change that number. Every such covariance must be finite and pass Cholesky.
A numerical failure stops the run and identifies the case, method, seed and
zero-based trial index. Failed trials are never silently dropped.

Use the `scenario` field to identify results. The original `faults` flag
continues to identify the baseline spike replay only. The chi-square bands
are comparison points under a matched Gaussian model. Deliberate mismatch,
gating and multimodal mixtures can invalidate that assumption. Read terminal
errors alongside the consistency scores. A small angular error alone can
hide large position and bias errors.

## Other studies

For the 15-state navigation filter, jump to [inertial navigation](#inertial-navigation).
For model selection, see [paired motion comparison](#paired-motion-comparison)
and [aerospace mode switching](#aerospace-mode-switching).
The first study covers the six-state attitude and gyro bias MEKF.

Run from the repository root with Python 3.12+. The wheel check builds both
distributions from source archives in a fresh environment. It runs the
stationary example before installing SciPy or Numba, then exercises all
four attitude predictors and both inertial predictors against independent references.

```sh
python3.12 -m scripts.ci --package quatops-estimation
```

The example starts tilted with an incorrect heading. A stationary gyro
reports a constant bias. Two nonparallel world vectors are observed in the
body every tenth sample. The filter uses the resulting attitude residuals
to estimate the bias through the attitude–bias cross covariance. The example
has no injected noise. The tests also simulate a moving body with noisy
measurements and a fixed random seed.

## What the filter estimates

[The filter](../packages/quatops-estimation/src/quatops_estimation/mekf.py) keeps a unit Hamilton **wxyz** quaternion
that maps body vectors into world coordinates and a three-axis gyro bias.
The Kalman step operates on a six-dimensional error. The first three
coordinates are local rotation errors in radians, the last three are additive
body gyro bias errors in rad/s. The covariance is 6×6. The quaternion
increment multiplies on the right, so the true orientation is
`q ⊗ Exp(δθ)`. This local convention must be used consistently during
prediction, measurement, injection and reset.

```python
import numpy as np

from quatops_estimation.mekf import State, observe_vector, predict

estimate = State(
    attitude=(1.0, 0.0, 0.0, 0.0),
    bias=(0.0, 0.0, 0.0),
    covariance=np.diag([0.1**2] * 3 + [0.02**2] * 3),
)
estimate = predict(
    estimate, (0.01, -0.02, 0.015), dt=0.01,
    gyro_std=0.002, bias_walk_std=0.0001,
)
estimate = observe_vector(
    estimate, world=(0, 0, 1), body=(0, 0.01, 0.99995), std=0.01,
)
```

Use one prediction per gyro interval. Supply a positive duration in seconds,
a **per-sample** rate standard deviation in rad/s and a bias random walk
in (rad/s)/√s. A gyro noise density requires conversion to sample statistics
for the sensor bandwidth. All noise parameters are isotropic.

Use corrections at the measurement time. A vector and its per-axis standard
deviation must have consistent physical units. One vector cannot resolve
rotation around itself. A raw accelerometer measures specific force, so
treating it as a fixed world reference during translation can bias the estimate.
For an independent attitude observation, use `observe_attitude` with a
body-to-world quaternion and a local angular standard deviation in radians.
Avoid counting the same sensor information twice.

## Equation map and implementation choices

Equation numbers refer to [Joan Solà, 2017, arXiv v1](https://arxiv.org/pdf/1711.02508v1#page=60).
The study uses the attitude and gyro-bias blocks of the local ESKF in §§5–6.

| Step | Source | Implementation and check |
| --- | --- | --- |
| Predict nominal attitude | (260c,e) | Hold the bias-corrected rate constant and compose the increment on the right. Test a noncommuting turn against SciPy. |
| Predict covariance | (261c,e), (263), (265), (269) | Transport angle error by the inverse increment. Use the first-order bias coupling `−I Δt` for short steps, with independent noise variances `gyro_std² Δt²` and `bias_walk_std² Δt`. Check the blocks separately. |
| Observe and correct | (272–278), §6.1 footnote on Joseph form | Solve the innovation system and update covariance in Joseph form. Compare against a separate information-form posterior. |
| Inject and reset | §§6.2–6.3, (285–294) | Use body `boxplus`, add the bias correction, and transport the full covariance. The next error mean is implicitly zero. |

The two observation models are QuatOps choices. For a world vector the
prediction is `v = R(q)ᵀ world`. Its local derivative is **positive**
`[v]×` because `Exp(−δθ) v ≈ v + v × δθ`. For attitude measurements
the innovation is body `boxminus(measured, estimate)` with a local identity
angle block. Quaternion sign changes preserve the measured orientation.

The reset uses the SO(3) right Jacobian at the injected increment.
Its first-order expansion is Solà's `I − [δθ]×/2` in (294).
The [tests](../packages/quatops-estimation/tests/test_mekf.py) differentiate the actual
re-centering map and the vector measurement with independent SciPy rotations.

This checkout-only study assumes small errors and synchronized, independent
observations. It has no outlier rejection, sensor calibration, or real IMU
qualification. It omits position, velocity, accelerometer bias and gravity
estimation. These checks are separate from the published operation catalog.

## Monte Carlo consistency with synthetic IMU increments

The [consistency study](imu_consistency.py) uses
[imu-error-model 0.1.4](https://pypi.org/project/imu-error-model/0.1.4/).
The following check creates a reusable `.venv-qualification` with editable
installs of both packages, the optional predictors and the external sensor
model. The simulator is only required for qualification. On Windows substitute
`.venv-qualification\Scripts\python.exe` for the interpreter path.

```sh
python3.12 -m scripts.ci qualification
.venv-qualification/bin/python packages/quatops-estimation/examples/demo.py
.venv-qualification/bin/python -m qualification.imu_consistency \
  --seed 47 --trials 100 --steps 100
```

The command prints JSON. Redirect it to a local file to compare runs.
Record Python, NumPy, SciPy and simulator versions alongside the seed.
Use different seeds for independent replications. Increasing the trial
count at the same seed reuses the original trials.

### Sensor and frame contract

- The body rotates at a fixed position for 100 intervals of 20 ms by
  default. SciPy supplies truth independently of the filter. The first IMU
  call establishes time zero. Both channels refer to the **start** body
  axes. Correct with the accelerometer first, then predict with the gyro.
- World +z points up. With no translation, integrating specific force
  gives the simulator input `velocity_without_gravity = (0, 0, 9.81 t)`.
  Actual world velocity remains zero. Do not use this model during
  translational acceleration without accounting for that acceleration.
- An independent simulated field observation every fifth interval provides
  heading information. The simulator supplies gyro and accelerometer errors.
  Initial attitude and field noise use separate random streams.
- Gyro and accelerometer white noise densities are 0.001 rad/s/√Hz and
  0.015 m/s²/√Hz. Divide by √dt for per-sample standard deviations.
  Use the simulator's `angular_rate` and `acceleration` properties directly.
- Initial attitude uncertainty is 0.02 rad per axis. Gyro turn-on bias
  has standard deviation 0.01 rad/s. With no correlation time the bias
  walk strength is 0.0002 (rad/s)/√s. The simulator advances the bias
  before returning the sample. Its final checkpoint supplies turn-on
  plus walking bias solely for scoring. The filter never sees bias truth.

### Reading the scores

Use one score of each kind per independent trial. Pooling adjacent timestamps
as independent trials would give unjustifiably narrow intervals.

| JSON field | Meaning | Expected mean |
| --- | --- | --- |
| `nees` | Final state error weighted by inverse estimated covariance. Stack the body rotation vector of `R_estimateᵀ R_truth` with true minus estimated gyro bias. | 6 |
| `accel_nis` | Final three-component accelerometer residual weighted by inverse innovation covariance, before the observation update. | 3 |

For N trials and dimension d, compare the mean with the 2.5% and 97.5%
quantiles of χ²(Nd) divided by N. See the
[innovation consistency derivation](https://kalman-filter.com/normalized-innovation-squared/).
These are approximate reference bounds for a nonlinear filter. High values
can indicate underestimated uncertainty or model mismatch. Low values can
indicate excessive uncertainty. Report excursions and replicate them with
fresh seeds. A single interval is unsuitable as a CI gate. The two RMSE
fields use the norm of the three-component error, in rad and rad/s.

### Covariance reference

The separate `covariance_comparison` holds body rate fixed at
(0.35, 0.2, −0.4) rad/s and propagates the same prior for one second
without observations. It compares the MEKF predictor at 10, 50, 100 and
200 Hz to a [Van Loan block exponential](https://filterpy.readthedocs.io/en/stable/common/common.html#filterpy.common.van_loan_discretization).
For the continuous local linear dynamics use angular blocks `−[ω]×`
and `−I`, with zero bias dynamics and diagonal driving noise intensities.
The exponential integrates bias noise into the angle and cross-covariance
blocks. The default predictor uses Solà's short-step approximation instead.

`relative_error` is the Frobenius norm of the covariance difference divided
by the reference norm, using radians and seconds throughout. Use this to
check time-step convergence for the frozen model. This calculation alone
cannot establish consistency under motion or real sensor errors.

## Choose a prediction method

| `predict` method | Covariance model | Dependencies |
| --- | --- | --- |
| `sola` (default) | Short-step bias coupling and independent discrete noise | NumPy |
| `closed_form` | Integrated transition and noise for the frozen six-state model | NumPy |
| `van_loan` | Block exponential of the same frozen model | NumPy and SciPy |
| `numba` | JIT-compiled closed-form covariance propagation | NumPy, SciPy and Numba |

All methods use the same
bias-corrected gyro sample, quaternion increment, measurement updates and
error reset. Only the predicted covariance differs.

For local errors, let `F = [[−skew(ω), −I], [0, 0]]`. The continuous
noise intensity `Q` has diagonal blocks `gyro_std² dt I` and
`bias_walk_std² I`. The extra dt converts the predictor's **per-sample**
gyro variance back to a rate noise intensity. The bias parameter already
has continuous-time units. With a held rate over one interval, compute

```text
exp(dt [[F, Q], [0, −Fᵀ]]) = [[Φ, B], [0, Φ⁻ᵀ]]
P_next = Φ P Φᵀ + B Φᵀ
```

The 12×12 exponential is exact for that frozen linear system. The IMU
simulator advances bias once per sample. It does not integrate a continuously
wandering bias within each interval. Agreement with the continuous reference
and estimator accuracy on simulated samples therefore answer different
questions.

### Closed form for isotropic noise

This is a QuatOps derivation for the local six-state model above. It assumes
constant corrected body rate over the interval and independent, isotropic
gyro noise and bias walk. Anisotropic or correlated inputs require a new
noise integral. The default Solà discretization remains available unchanged.

Let `T = dt`, `r = ω T`, `θ = ‖r‖`, `K = skew(r/θ)` and `K = 0` at rest.
Define `A(t) = exp(−skew(ω) t)` and `D(t) = ∫₀ᵗ A(s) ds`. Integrating the
angle error driven by a constant bias gives the upper-right transition
block `−D(T) = −T Jᵣ(r)`. The implementation uses
`hamilton.so3_right_jacobian` for this integral.

```text
Φ(t) = [[A(t), −D(t)], [0, I]]
Qd   = ∫₀ᵀ Φ(t) Q Φ(t)ᵀ dt
```

Because A is orthogonal, isotropic gyro noise contributes
`(gyro_std T)² I` to the angle block. For the bias walk let
`b = bias_walk_std² T`. Its contribution is

```text
Qd_bias = b [[T² M, −T L], [−T Lᵀ, I]]
L = ∫₀ᵀ D(t) dt / T²
M = ∫₀ᵀ D(t) D(t)ᵀ dt / T³
```

Expand `A(t) = I − sin(‖ω‖t) K + (1 − cos(‖ω‖t)) K²` and integrate,
using `K³ = −K`. With `sinc(x) = sin(x)/x` and `sinc(0) = 1`, this gives

```text
u = (1 − sinc(θ)) / θ²
L = I/2 − θ u K + (1 − sinc(θ/2)²) K²/2
M = I/3 + (1/3 − 2u) K²
```

Near zero, evaluate u by its even series starting at 1/6 to avoid
cancellation. At rest the bias contributions are `b T² I/3` to the
angle block and `−b T I/2` to each cross block. These terms remain
nonzero even when the instrument is stationary.

### Paired experiments

Use the optional environment above. Each invocation below replays the same
initial conditions, IMU noise, auxiliary field noise and clock stream for
the three standard methods. The JSON object has one entry per method. Use
`--method closed_form` for a single report. The original `--method both`
continues to select Solà and Van Loan.

```sh
.venv-qualification/bin/python -m qualification.imu_consistency --method all --timing
.venv-qualification/bin/python -m qualification.imu_consistency \
  --method all --dt 0.1 --steps 20
.venv-qualification/bin/python -m qualification.imu_consistency \
  --method all --rate-scale 10
.venv-qualification/bin/python -m qualification.imu_consistency \
  --method all --jitter 0.3
.venv-qualification/bin/python -m qualification.imu_consistency \
  --method all --dt 0.1 --steps 20 --rate-scale 10 --jitter 0.3 \
  --trials 1000 --seed 2026
```

- `dt` is nominal. Each jittered interval is uniform between
  `dt (1 − jitter)` and `dt (1 + jitter)`. The simulator and all predictors
  use the actual duration. Reject settings that could alias a turn of π or
  more between truth poses.
- A positive rate scale multiplies the entire truth rate. Zero gives a
  stationary case. The field measurement remains every fifth sample, so
  reducing the IMU frequency also reduces the field update frequency.
  Compare the methods within each scenario.
- `min_terminal_eigenvalue` is the smallest final covariance eigenvalue
  across trials. The state checks symmetry and positive semidefiniteness
  throughout prediction and correction.
- With `--timing`, `first_prediction_s` measures one call before the selected
  method's trials. For cold measurements run a single method in a fresh
  interpreter. Other methods in the same process may already have loaded
  shared dependencies. This excludes interpreter and study module startup.
- `prediction_us` is the median of seven warmed batches of 300 single
  predictions at the nominal dt and the fixed reference rate. It includes
  state validation and excludes sensor generation, corrections and startup.
  Record BLAS thread settings when comparing timings across machines.
- For Van Loan, the one-second comparison checks whether splitting an
  interval changes the result. The [independent tests](../packages/quatops-estimation/tests/test_mekf.py)
  also integrate the covariance differential equation numerically at a
  nonzero rate and verify the analytic zero-rate bias-noise blocks.

### Optional Numba closed form

Use this mode to benchmark repeated predictions. The NumPy and compiled
paths share one covariance function. QuatOps still supplies the rotation,
right Jacobian and skew matrix. The compiled portion assembles the transition,
propagates the covariance and adds the integrated noise. State validation
and quaternion updates run on every call. SciPy supplies the linear algebra
support for Numba's matrix products.

The qualification command installs the performance extra. The
default demo and `--method all` continue to work without Numba.

```sh
.venv-qualification/bin/python -m qualification.imu_consistency \
  --method all --include-numba --timing
.venv-qualification/bin/python -m qualification.imu_consistency --method numba --timing
```

The first explicit `predict(..., method="numba")` loads the compiler and
compiles or loads a disk-cached native specialization. A zero bias walk
skips the noise integral and can require a separate specialization. Warm
the actual signatures before a latency-sensitive loop. A disabled JIT is
an error for this mode. No automatic fallback changes the timed method.

To separate compilation from cache loading, run the same command twice
with a new cache directory. The first run populates it. Compare
`first_prediction_s` across processes and `prediction_us` within each.

```sh
cache_dir=$(mktemp -d)
for pass in 1 2; do
    NUMBA_CACHE_DIR="$cache_dir" \
        .venv-qualification/bin/python -m qualification.imu_consistency \
        --method numba --timing --trials 1 --steps 1
done
```

Use the one-step runs for timing only. Use the larger paired scenarios
above with `--include-numba` to assess estimator accuracy.

## Controlled qualification suite

Use [the qualification runner](mekf_qualification.py) to hold the aiding
schedule fixed while changing the gyro rate. Use the Monte Carlo environment
above. The default predictor is Solà. Run these commands from the repository
root.

```sh
python3.12 -m scripts.ci qualification
mkdir -p build/imu
.venv-qualification/bin/python -m qualification.mekf_qualification \
  --trials 50 --seed 2027 > build/imu/qualification.json
.venv-qualification/bin/python -m qualification.mekf_qualification \
  --case low_rate --seconds 3600 --trials 1 > build/imu/hour.json
```

Use `--case` for one scenario and `--method` for one prediction method.
Repeat a suite with the same seed to compare methods. Cases share random
streams by design. Treat trials within a case as independent and compare
cases in pairs. A single hour-long trial checks numerical endurance only.

| Cases | Controlled change from the six-second constant-turn baseline |
| --- | --- |
| `constant`, `stationary`, `tumbling`, `aggressive` | Sample a common continuous attitude trajectory at the selected sensor times. The aggressive trajectory runs the tumbling motion at five times the speed. |
| `low_rate`, `high_rate` | Change the gyro from 50 Hz to 10 or 100 Hz. The accelerometer stays at 10 Hz and the simulated field at 5 Hz. |
| `quiet`, `noisy` | Multiply both IMU white-noise densities, turn-on gyro bias standard deviation and bias walk strength by 0.25 or 4. The filter receives matching noise parameters. These are synthetic levels without manufacturer calibration. |
| `field_gap`, `stationary_gap` | Drop the middle third of field updates, respectively during a constant turn and at rest. Continue generating each missing observation so the recovery noise stream stays paired. |
| `accel_gap` | Withhold the accelerometer during the middle third. Continue gyro and field updates. |
| `aiding_gap` | Withhold both aiding sensors during the middle third. Continue gyro prediction. |

Generate all sensor samples during gaps to keep timing and noise paired.
The lag diagnostic restarts when each sensor resumes. A collinear second
reference cannot restore heading at rest. The [observability tests](../packages/quatops-estimation/tests/test_mekf.py)
compare angle and bias along the reference axis with unaided propagation,
then check the effect of a nonparallel reference.

For custom aligned clocks, each aiding frequency must divide the gyro rate.
Choose a duration divisible by three for the checkpoint comparisons.

```python
from qualification.mekf_qualification import Scenario, qualify

case = Scenario(seconds=12, gyro_hz=100, accel_hz=20, field_hz=4, field_gap=True)
report = qualify(case, method="closed_form", seed=47, trials=10)
print(report.nees, report.end)
```

The simulator uses independent model instances for the gyro and accelerometer.
Each integrates over its own interval. Accelerometer increments use the
start axes, so this offline study applies their equivalent specific-force
measurements at the interval start. This assumes fixed position, constant
world specific force and no transport latency. It does not simulate delayed
fusion. The same seed reproduces identical aiding inputs across gyro rates.
Gyro noise is sampled on each rate's own grid.

### Check consistency across scenarios

Run this from the repository root after `python3.12 -m scripts.ci qualification`.

```sh
.venv-qualification/bin/python -m qualification.mekf_qualification \
  --check --trials 50 --seed 2027
```

With `--check`, JSON includes `reports`, individual `checks` and a suite
`passed` flag. Exit status 1 indicates statistical rejection. Omitting
`--check` preserves the case-keyed report. Routine CI checks the seeded
50-trial low-rate case and exercises both failure tails with synthetic scores.

For each metric, multiply its ensemble mean by the number of independent
trials. Compare this sum with a chi-square distribution with six degrees of
freedom per trial for NEES and three for each NIS. Use twice the smaller
tail probability. Reject if it falls below 0.05 divided by the number of
tests selected (36 for all 12 scenarios). This Bonferroni correction allows
paired scenarios. Select the test family before running. A standalone case
has a different threshold. The individual 95% intervals remain unadjusted.

These are approximate consistency checks under the simulated noise and local
linearization assumptions. Passing does not establish observability or sensor
calibration. The study leaves measurement rejection disabled to avoid selecting
innovations by their scores. Separate tests inject a field spike and verify
that [optional NIS rejection](../packages/quatops-estimation/docs/attitude.md#reject-a-suspect-measurement)
preserves the prior and accepts the next clean reading.

### Interpret the report

- `nees`, `accel_nis` and `field_nis` use independent terminal trial scores as
  described above. Each measurement score uses that sensor's last available
  pre-update residual. The three scores have separate reference intervals.
- `accel_lag_one` and `field_lag_one` average the dot product of consecutive
  Cholesky-whitened innovations divided by three. Pairs never bridge an
  outage. A missing pair gives JSON null. Values near zero are a diagnostic
  for short-term correlation. Other lags and individual axes can still
  exhibit structure.
- `converged_trials` counts trials with a full second of consecutive predicted
  attitude samples below one degree of truth error. `median_convergence_s`
  is the median time when this first completes among successful trials.
  This criterion measures attitude settling only. Inspect bias RMSE separately.
- `first_third`, `second_third` and `end` report ensemble means of the
  filter's standard deviations along the estimated world vertical in body
  coordinates. They measure predicted uncertainty in local heading and the
  corresponding gyro-bias component, in rad and rad/s. The first two points
  precede the outage and the resumption of field updates. Compare with the
  matching continuously aided case. A projection onto the vertical is a
  local rotation error, distinct from Euler yaw near a singularity.

The filter consumes public QuatOps operations. The simulator and diagnostics
depend on the filter, with no reverse imports into QuatOps. Keep the study
files and generated reports outside the wheel and source distribution.

### Seeded outage comparison

With Python 3.12.16, NumPy 2.5.5, SciPy 1.18.1 and imu-error-model 0.1.3,
the default Solà run above (seed 2027, 50 trials per case) passed all 36
simultaneous checks. Two individual NEES means fell below the unadjusted
95% range of 5.078–6.997. The table also shows a separate repeat using
`--case accel_gap` or `--case aiding_gap` with `--seed 2028 --trials 100`.

| Outage | NEES, seed 2027 | NEES, seed 2028 | Field NIS, seed 2028 |
| --- | ---: | ---: | ---: |
| Accelerometer | 4.976 | 6.290 | 2.519 |
| Both aiding sensors | 5.026 | 6.549 | 2.534 |

The repeat put both NEES means inside 5.340–6.698. Both field NIS means
fell slightly below 2.539–3.499. These paired cases share the same field
noise stream. Keep the individual intervals visible when evaluating a new
sensor model or changing the aiding schedule.

## Compare filter algorithms and square roots

After `python3.12 -m scripts.ci qualification`, run

```sh
.venv-qualification/bin/python -m qualification.filter_methods \
  --trials 100 --seed 2027
```

The [benchmark](filter_methods.py) uses the same random draws for all eight
combinations of EKF, CKF, UKF and hybrid prediction with full and
factored storage. Each independent trial begins with noisy navigation
coordinates and known VTC coefficients. It predicts 100 ms of planar
turning flight from 24 m/s, then
observes body velocity with independent 0.1 m/s noise per axis. The body
orientation is fixed in truth. Analytic speed and heading supply the
reference velocity. The EKF observation uses centered differences.

The JSON reports posterior velocity vector RMSE, three-coordinate NEES
and median wall time in microseconds for prediction plus correction.
Timing excludes initialization, conversion for scoring and simulation.
Small differences can be timing noise. This short test does not establish
long-horizon calibration or a speed advantage for any storage format.

### Conditional cubature reference and checks

The implementation follows the supplied LaTeX transcription
`Davis_Sigma_Point_Update.tex` of Benjamin P. Davis, *Efficient Square-Root
Sigma-Point Filters Through Iterated Expectation Hybridization*, Revision 1,
pp. 4–9. The reference for this implementation is the transcription.
No external document is needed to run the code.

- The [conditional split](../packages/quatops-estimation/src/quatops_estimation/_sigma.py)
  implements the coordinate-permutation case of the orthonormal basis.
  Reorder the rows of the lower factor, triangularize by QR, then restore
  state row order. Only a leading block can skip refactorization. Keep all
  rows of the sampled columns. The remaining columns describe conditional
  uncertainty. The implementation uses the full posterior QR array, without
  assuming full rank for a truncated factor.
- [Prediction](../packages/quatops-estimation/src/quatops_estimation/filtering.py)
  applies Algorithm 3 to aerodynamic RK4 and the local gyro error transition.
  The unsampled columns have a constant linearized map. For instantaneous
  loads the coefficient map depends on the sampled flow. Each point therefore
  contributes a separate weighted conditional block. Invariant directions
  enter joint QR with zero measurement columns. The attitude reset follows
  conditioning.
- The paired benchmark uses **known** CVAC coefficients. Hybrid prediction
  samples velocity, then the body-velocity correction samples velocity and
  attitude using the Algorithm 4d reduction. Timing excludes acceleration
  observations and coefficient estimation.
- [Numerical checks](../packages/quatops-estimation/tests/test_hybrid.py)
  include the transcription's two-state example in leading and non-leading
  order, an independent conditional Gaussian calculation for all three
  load representations, a body-frame angular spread check and a separate
  marginal cubature calculation for RK4 with estimated coefficients.

## Paired motion comparison

Run the [comparison](motion_comparison.py) from the checkout root. The first
command sets up the environment and runs a small replay in local CI. The
second writes the full report to stdout. Redirect it to a local JSON file
to retain the results.

```sh
python3.12 -m scripts.ci qualification
.venv-qualification/bin/python -m qualification.motion_comparison \
  --trials 100 --seed 2027 --outage-seconds 2
```

Each trial shares one initial navigation estimate, 10 Hz gyro stream and
5 Hz position and velocity observations across five predictors. After two
seconds of aiding, withhold all position and velocity updates for the
specified duration. Score the prediction at the first returning observation
before applying either correction. Each trajectory has independent trials.
Only the IMU baseline also consumes accelerometer samples. All predictors
use the same simulated sensor errors as the inertial study below.

Truth comes from analytic trajectories starting at the origin with world
velocity (14, 3, −1) m/s. PV coasts. PVA adds constant acceleration.
PVAJ adds constant jerk. The last two draw zero-mean independent per-axis
acceleration and jerk where applicable, with standard deviations 0.6 m/s²
and 0.3 m/s³. The drag case has still air, balanced external forces and a
scalar quadratic factor drawn with mean 0.012 and standard deviation 0.002
in inverse meters. Matched filters know these distributions. They estimate
the individual values from observations. The four motion predictors assume
no extra translation process noise, which deliberately exposes mismatch.
The IMU baseline uses Solà prediction and the simulator's interval samples.

Read each result as follows.

- Position, velocity and local attitude RMSE are RMS vector norms. Compare
  position RMSE with the square root of the mean position covariance trace.
- NEES uses the joint nine-dimensional marginal of position, velocity and
  local attitude. The six-dimensional NIS uses one joint position and velocity
  innovation including the predicted cross-covariance. Both use one score
  per trial. The two-sided 95% chi-square intervals apply to individual
  means under calibrated Gaussian assumptions. They are approximate for
  nonlinear dynamics and do not provide simultaneous coverage across rows.
- The four translation models here have no attitude coupling, so they share
  gyro-only attitude errors. IMU propagation couples attitude to translation,
  allowing aiding to correct orientation. Comparisons with IMU therefore
  include the effect of additional sensor information.

In particular, check whether a low predicted uncertainty accompanies a large
observed error. A model can fit the aided segment and extrapolate poorly.
These synthetic cases exercise fixed assumptions during each trial. They
do not qualify automatic model switching or establish field performance.

## Friendship 7 IMU and IMM comparison

After [quick setup](#everyday-development), run the [navigation bank](friendship_bank.py).
The default flies one orbit with 72,725 HG1700AG58 samples at 10 Hz.
Each command streams one JSON record per completed configuration.
The full matrix runs sequentially and can take several minutes.

For an arbitrary bank or a short run, see the [vehicle walkthrough](experiments.md).
For this flight preset, `--phase-refresh` and `--mode-refresh` set the
base refresh intensities in inverse seconds (defaults 0.02 and 0.04).
The report and numeric trace retain both. Use `--blind` for gates based
on the estimate and IMU loads. The default uses the reference schedule.

```sh
.venv-qualification/bin/python -m qualification.friendship_bank
.venv-qualification/bin/python -m qualification.friendship_bank \
  --algorithm hybrid --square-root
.venv-qualification/bin/python -m qualification.friendship_bank \
  --matrix --seed 41 > /tmp/flight-bank.jsonl
.venv-qualification/bin/python -m qualification.friendship_bank --orbits 3
.venv-qualification/bin/python -m qualification.friendship_bank --profile ADIS16470
```

The matrix pairs EKF, CKF, UKF and Davis hybrid **prediction** in full
and square-root forms. The IMM stores full covariances between predictions.
Root modes factor each mixed prior and materialize the predicted covariance
before correction. All modes use the same EKF measurement rule. Changing
the seed changes sensor errors. By default, changing the profile keeps tuning fixed.

### Fly a powered mission from launch through splashdown

Use `--powered` for the coupled six-degree-of-freedom simulation. The
[flight integrator](_flight_dynamics.py) drives the same IMU, estimator
and reports as the prescribed baseline. These are synthetic vehicle and
guidance parameters. The experiment does not reproduce Mercury telemetry.

```sh
.venv-qualification/bin/python -m qualification.friendship_bank \
  --powered --lifting --inflation-s 5 --entry-models both --profile-noise \
  --blind --trace artifacts/powered/41.npz
.venv-qualification/bin/python -m qualification.flight_plots \
  artifacts/powered/41.npz --output artifacts/powered/plots
```

Start with `trajectory.png`, `powered.png` and `competition.png`. To compare
against ballistic entry, omit `--lifting`. To give the bank scheduled
eligibility, omit `--blind`. Use separate trace paths and output directories.
Omit `--powered` to return to the original ascent and circular orbit.

#### What drives the simulation

- **Launch.** Start on a rotating spherical Earth. Integrate position,
  velocity, body-to-world Hamilton attitude, body angular velocity and
  non-gravitational velocity increments together with DOP853. Two burns
  apply body +X thrust at constant mass flow with rotating-atmosphere
  drag. The pitch schedule and second-stage flow were fitted offline
  for a 200 km perigee, zero radial speed and 300 km target apogee.
  Stage one starts at 130,000 kg and burns 600 kg/s for 150 s. Stage
  two starts at 31,000 kg and burns about 95.12 kg/s for 270 s.
  Staging changes mass and inertia without a separation impulse.
- **Coast.** Continue from actual cutoff. Compute the period from the
  achieved specific energy and coast for the selected orbit count.
  The default powered trajectory reaches 7.814 km/s at cutoff, then
  flies a 200 × 300 km orbit inclined 32.99° with an 89.50 minute period.
  Only central gravity acts during coast. The IMU sees zero ideal
  specific force despite the changing inertial velocity.
- **Attitude.** Euler rigid-body dynamics use stage-specific diagonal
  inertias and an ideal proportional and damping torque controller.
  The capsule tracks the local orbital frame for coast and braking.
  The 36 s burn acts along actual body −Y. During lifting entry, the
  speed schedule commands bank. The projection of actual body +X normal
  to the relative airflow determines lift direction. Below 800 m/s the
  controller damps rates. Descending altitude events begin canopy
  deployment at 3 km and stop integration at sea level.
- **Limits.** The model omits J2, global weather, continuous inertia changes,
  actuator saturation, general aerodynamic torques and structural dynamics.
  The optional canopy stress cases add local wind and prescribed side loads.
  The default estimator assumes fully developed drag. Sensor outages are
  synthetic and the sensor-gated bank still assumes a launch prior.

The [dynamics tests](tests/test_flight_dynamics.py) check state continuity
at every handoff, orbital energy and angular momentum conservation,
attitude rates, thrust direction, staging and altitude events.

#### Powered qualification results

With the command above, seeds 41–44 all reached sea level without
premature canopy selection. Each run processed 76,597 sensor intervals.
Between 80 and 30 km on descent the mean CVAC posterior mass was
99.58–99.87% across lifting runs and 0.028% on the seed-41 ballistic
control. These are repeated sensor draws on the same vehicle trajectory.

| Phase | Position RMS (m) | Velocity RMS (m/s) | Attitude RMS (°) | Acceleration RMS (m/s²) |
|---|---:|---:|---:|---:|
| Ascent | 1.216 | 0.129 | 0.134 | 0.017 |
| Coast | 0.445 | 0.0045 | 0.078 | 0.0014 |
| Retrofire | 0.963 | 0.127 | 0.061 | 0.0047 |
| Entry | 1.221 | 0.155 | 0.069 | 0.018 |
| Canopy | 2.508 | 1.794 | 0.066 | 0.022 |

The table uses seed 41. The first retrofire block straddled ignition.
Averaging free fall and thrust in that block drove the estimated mass
and bias off course. Splitting at the measured load change reduced
retrofire velocity RMS from 1.747 to 0.127 m/s on that replay.

#### Estimate parachute deployment

Add `--estimate-inflation` to let an opening canopy compete with the
three steady canopy hypotheses. In Python use `run(mission, blind=True,
estimate_inflation=True)`. The independent `--inflation-s` option sets
the simulated ramp duration. The estimator receives neither its duration
nor its onset in the sensor-gated run.

```sh
mkdir -p artifacts/opening
for seed in 41 42 43 44; do
  .venv-qualification/bin/python -m qualification.friendship_bank \
    --powered --lifting --entry-models both --profile-noise --blind \
    --inflation-s 5 --estimate-inflation --seed "$seed" \
    --trace "artifacts/opening/$seed.npz" > "artifacts/opening/$seed.json"
done
.venv-qualification/bin/python -m qualification.flight_plots \
  artifacts/opening/4*.npz --output artifacts/opening/plots
```

Open `deployment.png` to see the handoff, estimated drag, acceleration
and velocity error. The plot aligns to the first block ending under canopy.
The JSON `deployment_s` measures time from simulated onset to 90% combined
canopy probability, including the opening mode. It measures detection,
not time to full inflation.

The mixed bank gains a thirteenth mode, `chute/inflating`. Phase prior
mass stays fixed. This mode inherits navigation, starts with capsule drag
(0.002 ± 0.0005 m²/kg) and retains its own drag history. It estimates
effective drag with a random walk of 0.01 m²/kg per √s. Each perturbation
acts over the whole block. The integrator's drag sensitivity propagates
its covariance into position and velocity so the force update corrects
the same interval. While canopy is eligible, scalar models approximate
the interval mean load at the midpoint by stepping back from the predicted
endpoint. The steady hypotheses regain probability as drag stabilizes.
This model allows fluctuations in exposed area and imposes no opening curve.

For the control, omit `--estimate-inflation` and change the output directory.
The powered five-second runs had identical truth and observation epochs
in each pair. Ranges cover four sensor draws on one trajectory.

| Canopy metric | Steady hypotheses only | With opening mode and midpoint load |
|---|---:|---:|
| Velocity RMS (m/s) | 1.791–1.795 | 0.053–0.061 |
| Velocity RMS over first ten block endpoints (m/s) | 11.93–11.95 | 0.20–0.27 |
| Peak velocity error (m/s) | 35.17–35.18 | 0.43–0.71 |
| Position RMS (m) | 2.28–2.62 | 0.69–0.97 |
| Detection delay (s) | 1.2 | 0.7 |
| Mean position/velocity NIS at fixes | 17.23–17.56 | 5.54–5.78 |
| Mean position/velocity NEES at block endpoints | 18.08–22.19 | 2.00–3.15 |

Neither bank selected canopy early. Both statistics have six components.
The low NEES suggests conservative covariance. These correlated samples
do not establish statistical calibration. With the opening mode alone
and the original endpoint load, velocity RMS was 0.297–0.309 m/s.

**Fast openings remain difficult.** Holding the estimator fixed and
varying only truth duration on seed 41 gave velocity RMS of 0.608, 0.237
and 0.061 m/s for instantaneous, two-second and nine-second inflation.
The instantaneous case reached 13.68 m/s peak error when deployment fell
inside a half-second block. The model estimates interval drag and cannot
resolve sub-block deployment timing.

#### Resolve rapid loads and check canopy covariance

Add `--adaptive-intervals` for blockwise replay at variable cadence. It
works independently of `--estimate-inflation`. The bank buffers the usual
block and checks the range of measured specific force magnitudes, including
the preceding sample to catch a jump at a boundary. Above 1 m/s² it replays
the entire block one IMU sample at a time. Each step uses its actual elapsed
time for prediction, switching, noise integration and force correction.
The next quiet block resumes normal batching. This test runs throughout
flight and uses no phase labels. A direction change at constant magnitude
does not trigger it. Decisions need a complete block, so the extra sample
endpoints do not imply reduced online detection latency.

Position/velocity and star fixes remain on the original block endpoints.
RMS errors and `mean_pv_nees` use elapsed time weights. `mean_pv_nis`
averages the six-component innovation score once per available fix.
`peak_velocity_m_s` includes every new endpoint. The existing `pv_nees`
and `pv_nis` are still the final state and last available fix scores.
Use the phase summaries to compare runs whose adaptive grids differ.

`--canopy-noise` controls the continuous white acceleration spectral
density of the three steady canopy modes in m²/s³. It leaves the opening
mode's drag diffusion and all entry models unchanged. The default remains
0.005. The study requires positive noise because damping with zero
excitation led to singular covariance during sensor conditioning.

For a vertical descent, the accelerometer still measures a large support
force after the canopy settles. With `--canopy-force-floor F`, the extra
standard deviation for averaging is `F + 0.05 * abs(|reading| - |gravity|)`
in m/s² while canopy is eligible. Elsewhere, or with this option omitted,
it remains `0.03 + 0.05 * |reading|`. Its variance adds to the instrument
covariance. This heuristic assumes nearly vertical terminal descent and
applies to every competing mode at that gate. It can underestimate model
error during a turn at constant load.

```sh
mkdir -p artifacts/canopy-fit
for seed in 43 44; do
  for duration in 0 2 5 9; do
    out="artifacts/canopy-fit/$seed-$duration"
    .venv-qualification/bin/python -m qualification.friendship_bank \
      --powered --lifting --entry-models both --profile-noise --blind \
      --estimate-inflation --adaptive-intervals --inflation-s "$duration" \
      --canopy-noise 1e-5 --canopy-force-floor 0.003 \
      --seed "$seed" --trace "$out.npz" > "$out.json"
  done
done
.venv-qualification/bin/python -m qualification.flight_plots \
  artifacts/canopy-fit/43-2.npz --output artifacts/canopy-fit/plots
```

Open `canopy-consistency.png` for interval lengths and six-component
position/velocity scores during opening and throughout descent. To isolate
cadence, omit both noise options and compare with the same run without
`--adaptive-intervals`. Use separate output directories.

For seed 41, the original opening estimator and adaptive replay had
identical position/velocity and star fix timestamps at all four durations.
Peak errors include the extra endpoints. The slower ramp shows a tradeoff.

| Inflation (s) | Original peak (m/s) | Adaptive peak (m/s) | Adaptive velocity RMS (m/s) |
|---:|---:|---:|---:|
| 0 | 13.68 | 0.55 | 0.053 |
| 2 | 4.89 | 0.55 | 0.056 |
| 5 | 0.52 | 0.34 | 0.057 |
| 9 | 0.23 | 0.53 | 0.063 |

A five-second sweep on seeds 41–42 tested steady densities 0.005,
1e-4, 1e-5, 1e-6 and 1e-7. Velocity RMS changed by less than 0.0001 m/s
below 1e-5. We used 1e-5 for the paired check and tested a 0.003 m/s²
averaging floor to reduce the steady-load allowance.

The table averages each flight's canopy score equally across the eight
seed/duration pairs above. All use adaptive intervals with the same sensor
draws within each pair. The second row changes only the steady density.
The third also changes the load allowance.

| Canopy settings | Position RMS (m) | Velocity RMS (m/s) | Accel RMS (m/s²) | Mean PV NEES | Mean PV NIS |
|---|---:|---:|---:|---:|---:|
| Original noise | 0.691 | 0.053 | 0.0277 | 1.96 | 5.61 |
| Density 1e-5 | 0.519 | 0.039 | 0.0274 | 1.52 | 6.03 |
| Density 1e-5 and floor 0.003 | 0.496 | 0.035 | 0.0059 | 2.75 | 6.10 |

The combined setting slightly increased instantaneous-opening peak error
(up to 0.62 m/s). For six further seeds 45–50 with durations 0, 4, 8, 0,
4 and 8 seconds, mean velocity RMS was 0.031 m/s, mean NIS 6.21 and mean
NEES 4.34. No early canopy selections occurred. NIS is close to the
six-dimensional reference, but NEES ranged from 2.69 to 7.91 on those
six runs. The posterior remains conservative on average. Reusing seeds
across durations and sampling consecutive estimates creates dependence.
These are tuning experiments on synthetic vertical descent, insufficient
to establish calibration for other vehicles, wind or canopy oscillations.

#### Test canopy tuning against lateral motion

Use `--canopy-stress` with `--powered` to disturb the simulated vehicle
while the filter continues to assume a rotating atmosphere with no wind.
These deterministic cases start at deployment. They leave launch, orbit
and entry unchanged. The amplitudes are synthetic test choices.

| Case | Change to simulated truth |
|---|---|
| `none` | Original symmetric opening in still air relative to the rotating Earth |
| `wind` | Eastward wind ramps in over four seconds with a cubic smoothstep. Its speed is 5 m/s plus a 1.5 m/s sinusoid with a 30 s period. Drag uses velocity relative to this moving air. |
| `swing` | Six-second sinusoidal side load with amplitude 6% of drag times the open fraction |
| `asymmetric` | Two equal halves open over 0–75% and 25–100% of the inflation interval. Mean opening determines drag. Side load scales with 12% of drag times the difference in opening. |
| `combined` | Wind, swing and staggered opening together |

The last two cases require positive `--inflation-s`. Side loads act along
local north projected perpendicular to air-relative velocity. They change
direction without adding air-relative power. A 3 cm effective radial lever
arm and a 1500 kg reference mass convert the side acceleration to torque.
The integrator propagates angular rate, attitude and impulse into the IMU
simulation. Swing is a prescribed load, without flexible lines, an
independent canopy mass or a solved pendulum. Wind here represents a
localized disturbance during descent, not a weather profile.

Run the same settings for every case. The loop uses two sensor
draws. To compare with the original noise settings, remove the two
noise options and use a different output directory.

```sh
mkdir -p artifacts/canopy-stress
for seed in 43 44; do
  for case in none wind swing asymmetric combined; do
    out="artifacts/canopy-stress/$seed-$case"
    .venv-qualification/bin/python -m qualification.friendship_bank \
      --powered --lifting --entry-models both --profile-noise --blind \
      --estimate-inflation --adaptive-intervals --inflation-s 5 \
      --canopy-noise 1e-5 --canopy-force-floor 0.003 \
      --canopy-stress "$case" --seed "$seed" --trace "$out.npz" > "$out.json"
  done
done
.venv-qualification/bin/python -m qualification.flight_plots \
  artifacts/canopy-stress/43-combined.npz \
  --output artifacts/canopy-stress/plots
```

For disturbed traces, `canopy-motion.png` compares east and north velocity
with the estimate and shows angular rate and attitude error. Check
`canopy-consistency.png` alongside it. Adaptive intervals and splashdown
times can differ across scenarios, so compare phase scores instead of
aligning rows by index.

**The vertical-descent tuning fails under sustained lateral loads.**
These are averages of per-flight canopy scores from 20 powered replays
(two seeds, five cases, two noise settings). Both banks used adaptive
intervals and the opening hypothesis. Each pair shared the same trajectory,
sample epochs and instrument bias history. Neither bank selected canopy
early. The two seeds are a diagnostic comparison, not a population study.

| Truth | Original velocity RMS (m/s) | Tuned velocity RMS (m/s) | Tuned position RMS (m) | Tuned attitude RMS (°) | Tuned mean PV NEES | Tuned mean PV NIS |
|---|---:|---:|---:|---:|---:|---:|
| Still air | 0.052 | 0.033 | 0.50 | 0.073 | 2.63 | 6.08 |
| Wind | 3.885 | 5.103 | 357.33 | 2.866 | 5,863,945 | 15,413 |
| Swing | 0.293 | 3.350 | 59.93 | 1.852 | 46,349 | 944 |
| Asymmetric | 0.154 | 0.153 | 1.72 | 0.079 | 517 | 7.47 |
| Combined | 3.899 | 6.114 | 364.40 | 2.243 | 8,243,051 | 16,537 |

Both consistency scores have a reference mean of six. The large values
indicate severe overconfidence. On seed 43 in the combined case, after
the first 15 seconds, east velocity averaged 4.99 m/s in truth, 1.23 m/s
with original noise and 0.005 m/s with the tighter tuning. Scalar drag
cannot represent independent air motion. Changing noise alone leaves this
bias in place. Keep these settings experimental.

#### Compete scalar, wind and oscillating canopy models

Set `competing_canopy=True` in `qualification.friendship_bank.run` or
add `--competing-canopy`. This replaces the three scalar coefficient laws
for deployed descent. Omit the flag to reproduce the scalar-only controls.
The optional `--estimate-inflation` still adds a separate opening mode.
All modes use the same IMU blocks and aiding. No model receives the
disturbance label, deployment time, wind history or swing phase.

| Mode | Navigation plus estimated parameters | Dynamics |
|---|---|---|
| `chute/scalar` | 16 states | Constant scalar drag coefficient in a rotating atmosphere |
| `chute/wind` | 20 states | Scalar drag with local east and north wind components and their rates of change |
| `chute/oscillating` | 24 states | Wind plus two transverse acceleration states and their rates |
| `chute/inflating` (optional) | 18 states in this bank | Rapidly varying drag and horizontal wind during opening |

Each mode keeps its own parameter history on self transitions. Cross-mode
transfers carry the 15-state navigation marginal and initialize the
destination parameters afresh. The wind and oscillating modes start with
horizontal ground velocity as the wind estimate and 1.5 m/s independent
slip uncertainty per axis. The navigation covariance and its cross terms
with the new wind estimate propagate through that initialization. Phase
switching allocates canopy mass before splitting it over hypotheses.
Adding the opening mode does not increase total canopy prior mass.

The wind-rate model integrates a local trend with interval noise. Wind
and rate innovations have standard deviations of 0.025 m/s and 0.08 m/s²
per √s. During opening the wind prior is zero with 2 m/s uncertainty and
2 m/s per √s diffusion, allowing rapid deflections as the canopy fills.

The wind components use the local east/north basis at the current position
and are in m/s relative to the rotating atmosphere. This basis is undefined
at the poles. The oscillating model propagates a damped harmonic oscillator
in each horizontal direction, with a 5.5 s period and a 0.08/s envelope decay
rate. At each RK stage the model projects its acceleration into the plane
normal to air-relative velocity. The force update uses the same model,
including backward propagation to the midpoint for interval readings when
the opening mode is enabled. Acceleration states are in m/s² and rates in
m/s³. Wind and swing can explain similar short-term acceleration. The
posterior probabilities measure model support, not unique physical causes.

```sh
mkdir -p artifacts/canopy-models
for seed in 43 44; do
  for case in none wind swing asymmetric combined; do
    out="artifacts/canopy-models/$seed-$case"
    .venv-qualification/bin/python -m qualification.friendship_bank \
      --powered --lifting --entry-models both --profile-noise --blind \
      --estimate-inflation --adaptive-intervals --inflation-s 5 \
      --canopy-noise 1e-5 --canopy-force-floor 0.003 --competing-canopy \
      --canopy-stress "$case" --seed "$seed" --trace "$out.npz" > "$out.json"
  done
done
.venv-qualification/bin/python -m qualification.flight_plots \
  artifacts/canopy-models/43-combined.npz \
  --output artifacts/canopy-models/plots
```

Open `canopy-models.png` for mode probabilities, wind and swing estimates.
Read `parameter_names` for the last axis of `parameters` and `parameter_std`.
The original eight columns keep their order. Competing traces append
east/north pairs for wind, wind rate, transverse acceleration and jerk.
Use `modes` for the second axis. Inactive or absent values are NaN.

The table averages two full-flight replays (seeds 43 and 44) per case
over the canopy phase. Both banks used identical truth, sampling times,
biases and the tighter noise settings above. RMS columns average the two
per-flight RMS values. NEES and NIS cover joint position and velocity
and have a reference mean of six.

| Truth | Scalar bank velocity RMS (m/s) | Competing velocity RMS (m/s) | Competing position RMS (m) | Competing NEES | Competing NIS |
|---|---:|---:|---:|---:|---:|
| Still | 0.033 | 0.068 | 0.73 | 4.09 | 6.12 |
| Wind | 5.103 | 0.082 | 0.98 | 5.39 | 6.07 |
| Swing | 3.350 | 0.111 | 1.20 | 11.66 | 6.48 |
| Asymmetric | 0.153 | 0.044 | 0.47 | 2.31 | 6.13 |
| Combined | 6.114 | 0.084 | 0.99 | 5.29 | 6.08 |

After the first 15 seconds the highest mean posterior favored wind in
both wind cases and oscillation in both swing and both combined cases.
The estimated mean east wind in combined runs was 5.01 and 4.98 m/s.
On still seed 44 the wind model won with an estimate near zero. The
simpler bank tracked still air more accurately. Swing seed 44 had mean
NEES 19.0, so covariance calibration remains open.

Six further flights used wind, swing and combined disturbances with
2 s opening on seed 45 and 9 s on seed 46. Velocity RMS ranged from
0.073 to 0.095 m/s. The oscillator won the short-opening wind-only
case. These spot checks vary both seed and duration and cannot isolate
a duration effect. All scenarios are synthetic.

#### Calibrate opening and check model discrimination

A premature transfer from the opening mode to stable drag can collapse
the estimated lateral uncertainty while the canopy is still braking.
On swing seed 44 (5 s opening), the original bank reached PV NEES 778
near opening. The adaptive bank peaked at 20.4 and reduced the canopy
mean from 19.0 to 5.4. This flight was used for development.

Use `--adaptive-canopy` with `--competing-canopy` in the flight CLI, or
pass `adaptive_canopy=True, competing_canopy=True` to the bank replay.
The option changes the transition probabilities using the **previous**
estimate. The regular phase switching law still sets the total probability
of canopy flight in each row. Two experimental rules redistribute it.

1. With `--estimate-inflation`, if the opening mode has over half of the
   posterior and predicts outward radial acceleration above 0.8 m/s²,
   keep the canopy allocation on opening for the next step. Recheck at
   every prediction. This avoids a fixed timer tied to truth.
2. Otherwise, an oscillating mode can release probability to wind and
   wind can release probability to scalar drag. For each source, compute
   the squared Mahalanobis distance D² of its four additional states from
   zero using their joint marginal. Include rates so that a zero crossing
   alone does not imply a stationary canopy. Transfer the fraction
   `1 - exp(-rate * dt)` of the self-transition with
   `rate = 4 exp(-D² / 2)` per second. This is a heuristic switching
   intensity. It is separate from the measurement likelihood.

Run matched, full one-orbit synthetic flights from the repository root.
Each block draws a unique IMU and aiding seed plus a uniform 2–9 s
opening duration rounded to 0.01 s. All five stress cases share those
draws within a block. The default four blocks (design seed 127) are for
development. The following eight blocks (128) use disjoint flight seeds.
Allow about 1 GB per 40-flight directory. Adjust workers for your CPU.

```sh
mkdir -p artifacts
.venv-qualification/bin/python -m qualification.canopy_ensemble \
  artifacts/can-holdbase --seed 128 --blocks 8 --workers 4 \
  > artifacts/can-holdbase.json
.venv-qualification/bin/python -m qualification.canopy_ensemble \
  artifacts/can-holdadaptive --seed 128 --blocks 8 \
  --workers 4 --adaptive-canopy \
  > artifacts/can-holdadaptive.json
```

Use fresh directories or append `--score-only` to the Python command to
check settings and rescore existing traces. The same competing models,
adaptive integration, opening hypothesis, sensor gates, and profile noise
apply to both runs. The default steady acceleration density is 1e-5 m²/s³
and the force floor is 0.003 m/s² in this study. Both are CLI options.

NEES and velocity RMS use elapsed time. Handoff covers the first 15 s of
canopy records, with crossing intervals apportioned to each window. NIS
counts each PV fix once. Coverage measures time inside the nominal 95%
six-dimensional PV ellipsoid. Each flight has equal weight in its group.
A win means the highest time-averaged posterior after handoff was scalar
for still or asymmetric descent, wind for wind alone, and oscillating for
swing or combined disturbances. The report also gives the probability
assigned to that expected mode, including misclassifications.

On the 20 development flights, raising density to 0.0005 and force floor
to 0.007 reduced the peak NEES only from 75.4 to 73.0, lowered settled
NEES from 4.55 to 3.67 and raised velocity RMS from 0.065 to 0.070 m/s.
We kept the original noise for the held-out comparison.

| Held-out metric | Fixed switching | Adaptive switching |
|---|---:|---:|
| Expected settled mode wins | 40/40 | 40/40 |
| Velocity RMS (m/s) | 0.0622 | 0.0590 |
| Handoff PV NEES | 17.07 | 4.77 |
| Settled PV NEES | 5.49 | 4.75 |
| Overall PV NEES | 6.27 | 4.75 |
| Worst instantaneous PV NEES | 2168.65 | 50.75 |
| PV NIS | 5.92 | 5.88 |
| Nominal 95% coverage | 96.54% | 97.90% |
| Swing-only PV NEES | 12.07 | 5.53 |
| Swing-only coverage | 92.34% | 96.64% |

Swing seed 82729 drove much of the difference. Its 4.10 s opening led
to nearly all posterior mass on scalar drag at 5.2 s under fixed switching.
Peak NEES fell from 2168.65 to 9.02 on that flight. Adaptive switching
still had a still-air peak of 50.75 on seed 85482 (fixed 44.4). Both
policies chose the expected settled mode on all held-out cases, so these
flights do not establish better discrimination. The new policy remains
opt-in. Coverage suggests conservative covariance in still air and after
asymmetric opening. Repeated epochs are correlated and the 40 flights
share eight seed blocks. Wind and oscillation waveforms are prescribed.
These descriptive results do not establish statistical calibration for
other waveforms, sensors or real flights.

#### Randomize wind, gusts and swing

Add `--randomize-canopy` to the ensemble command to vary the forcing.
Without it the original eastward wind and undamped sinusoid remain
available for controlled comparisons. The profile generator uses a
separate random stream. Keeping the design seed and block count fixed
preserves the sensor and aiding seeds and deployment durations. Each
block shares one profile across its five synthetic flights. Wind alone
uses only the wind components, swing alone uses only the oscillator,
and combined uses both with asymmetric opening. Still and asymmetric
controls ignore the sampled profile.

These are synthetic stress ranges chosen to span both sides of the
filter's 5.5 s oscillator period. They have no flight-data calibration.
All draws are uniform within each range.

| Truth parameter | Range |
|---|---|
| Mean wind speed | 3–7 m/s |
| Direction of mean flow and each gust | Independently 0–360°, measured from east toward north |
| Slow gust | 0.015–0.05 Hz, 0.5–1.5 m/s peak |
| Intermediate gust | 0.05–0.12 Hz, 0.2–0.6 m/s peak |
| Fast gust | 0.12–0.30 Hz, 0.075–0.225 m/s peak |
| Swing frequency | 0.12–0.25 Hz |
| Initial swing amplitude | 3.5–9% of drag before area scaling and transverse projection |
| Swing envelope decay rate | 0.001–0.006 per second |
| Phase of each gust and swing | Independently 0–360° |

The wind is the vector sum of mean flow and three sinusoids, with the
same four-second smooth onset as the control. Swing uses a northward
reference projected normal to the airflow and an exponential envelope
`exp(-decay_per_s * t)` where `t` is canopy age. The solver evaluates
a continuous waveform at each stage. It never draws noise inside a step.
The estimator receives no profile information.

```sh
mkdir -p artifacts
.venv-qualification/bin/python -m qualification.canopy_ensemble \
  artifacts/can-weather --seed 128 --blocks 8 --workers 4 \
  --adaptive-canopy --randomize-canopy > artifacts/can-weather.json
.venv-qualification/bin/python -m qualification.flight_plots \
  artifacts/can-weather/41017-combined.npz --output artifacts/can-weather/plots
```

The report's `canopy_profiles` maps each flight seed to the exact
draws. Each trace stores the profile as JSON in `canopy_profile`.
The dashed lines in `canopy-models.png` show the simulated wind.
Use `--score-only` with the same settings to check the stored profiles
and regenerate the scores. To replay a single case, take the profile's
`seed` as `--canopy-seed` and retain the flight's own `--seed`.

```sh
.venv-qualification/bin/python -m qualification.friendship_bank \
  --powered --lifting --entry-models both --profile-noise --blind \
  --estimate-inflation --adaptive-intervals --inflation-s 4.84 \
  --canopy-noise 1e-5 --canopy-force-floor 0.003 \
  --competing-canopy --adaptive-canopy --canopy-stress combined \
  --seed 41017 --canopy-seed 2618301775 --trace artifacts/can-weather/replayed.npz
```

With the same adaptive bank and eight seed blocks as above, the 40
randomized flights gave the following canopy scores.

| Case | Expected mode wins | Velocity RMS (m/s) | PV NEES | Peak PV NEES | PV NIS |
|---|---:|---:|---:|---:|---:|
| Still | 8/8 | 0.035 | 3.85 | 50.75 | 5.92 |
| Asymmetric | 8/8 | 0.034 | 3.72 | 12.80 | 5.88 |
| Wind | 8/8 | 0.076 | 5.38 | 23.03 | 5.86 |
| Swing | 5/8 | 0.075 | 5.48 | 157.21 | 5.86 |
| Combined | 8/8 | 0.076 | 5.89 | 27.93 | 5.86 |

The wind mode won swing-only seeds 13771, 51761 and 42979. Seed 51761
had the largest NEES excursion. Mean velocity RMS stayed at 0.059 m/s
across both designs, but the worst instantaneous NEES rose from 50.75 to
157.21. Nominal 95% coverage was 97.25%. Check transient uncertainty
and the separation of drift from decaying swing before retuning.

These eight draws happened to put all mean flow directions in the
western half-plane (90.6° to 246.0° from east). Direction has full-circle
support in the generator. More blocks are needed for directional coverage.
The gust model is a finite sum of sinusoids and the swing axis remains
prescribed. Treat these runs as sensitivity tests.

#### Distinguish gusts from swing with the IMU

Use `--coupled-canopy` for an experimental extension to adaptive
switching. This CLI option enables the competing and adaptive canopy
settings. In Python, pass `competing_canopy=True, adaptive_canopy=True,
coupled_canopy=True` to `qualification.friendship_bank.run`.

In this synthetic vehicle, a transverse line load also applies torque
through a short lever arm. Gusts change air-relative drag without
directly applying that torque. Similar translational accelerations can
therefore have different angular signatures. This assumption needs
separate testing for a vehicle with off-center drag, turbulence-induced
torque, control inputs or a different suspension.

The cue uses only completed IMU blocks and estimated navigation states.
It starts when a deployed canopy mode leads and resets on leaving that
set. The opening brake rule still takes precedence.

- Rotate bias-corrected mean specific force and angular rate into world
  axes. Compare local up crossed with specific force against the change
  in angular rate per second. Match the midpoint of each rate difference
  with the average of the two adjacent load vectors.
- Start after at least six seconds and seven blocks. Retain the latest
  12.5 seconds (one cycle at 0.08 Hz), including the crossing interval.
  Require angular acceleration RMS ≥ 0.002 rad/s², squared mean magnitude
  ≤ 30% of mean square, and peak square ≤ five times mean square. These
  guards limit responses to weak motion, sustained turns and shocks.
- Center both vector sequences and weight by elapsed time. Require
  transverse RMS above 0.04 m/s² and normalized alignment above 0.55.
- For uninterrupted support of duration s seconds, transfer a fraction
  `1 - exp(-min(24, 6*s) * dt)` of each row's scalar and wind probability
  to the oscillator before prediction. The total canopy prior stays fixed.
  A failed window returns immediately to ordinary adaptive switching.
  This is a heuristic prior using past observations. At full strength it
  can dominate a half-second prediction. The current block still supplies
  its usual measurement likelihood once.

The `swing_support_s` trace column records the duration used for each
prediction. Shading in `canopy-models.png` marks support. Read the cue
alongside posterior probabilities and PV consistency, especially when
a more complex model wins with a very high posterior.

##### Matched frequency challenge

`--stratified-canopy` draws one mean wind direction within each equal
angular sector. A shuffled grid from 0.08 through 0.325 Hz, inclusive,
assigns one frequency to each block. That block's third gust and swing
share it exactly, including in the combined case. All other profile
draws follow the randomized design. The eight-block run covers eight
directions and eight frequencies in pairs, not their Cartesian product.

```sh
mkdir -p artifacts
.venv-qualification/bin/python -m qualification.canopy_ensemble \
  artifacts/can-grid --seed 129 --blocks 8 --workers 4 \
  --stratified-canopy --adaptive-canopy > artifacts/can-grid.json
.venv-qualification/bin/python -m qualification.canopy_ensemble \
  artifacts/can-longcue --seed 129 --blocks 8 --workers 4 \
  --stratified-canopy --coupled-canopy > artifacts/can-longcue.json
```

Append `--score-only` to rescore either directory. For an individual
stratified flight, supply the saved profile to the bank CLI. The canopy
seed alone cannot recover the sector and frequency assignments.

```sh
.venv-qualification/bin/python -c 'import json
with open("artifacts/can-longcue.json") as f:
    print(json.dumps(json.load(f)["canopy_profiles"]["86821"]))' > artifacts/profile.json
.venv-qualification/bin/python -m qualification.friendship_bank \
  --powered --lifting --entry-models both --profile-noise --blind \
  --estimate-inflation --adaptive-intervals --inflation-s 8.08 \
  --canopy-noise 1e-5 --canopy-force-floor 0.003 --coupled-canopy \
  --canopy-stress combined --seed 86821 \
  --canopy-profile artifacts/profile.json \
  --trace artifacts/can-grid-replay.npz
```

##### Results and limits

We tuned the cue on the three earlier swing misses and recovered all
three (13771, 51761, 42979). On design seed 129, a six-second window
improved the original 34/40 settled winners to 38/40 but missed both
0.08 Hz swing cases. Extending the retained history to one slow cycle
used those results. The final comparison below is tuning evidence on
the same grid. It does not measure independent generalization.

| Metric | Adaptive | With coupled IMU cue |
|---|---:|---:|
| Expected settled winners | 34/40 | 40/40 |
| Wind-only winners | 8/8 | 8/8 |
| Swing-only oscillator winners | 5/8 | 8/8 |
| Combined oscillator winners | 5/8 | 8/8 |
| Velocity RMS (m/s) | 0.0663 | 0.0625 |
| Mean PV NEES | 17.64 | 5.67 |
| Peak PV NEES | 8388.02 | 46.59 |
| Mean PV NIS | 6.13 | 6.01 |
| Nominal 95% PV coverage | 92.86% | 94.06% |

The cue remained inactive for all 24 still, asymmetric and wind-only
controls. Their posterior probabilities were identical. At 0.325 Hz
(seed 81889, swing only), peak NEES fell from 8388.02 to 20.29.
At 0.08 Hz (seed 53175, swing only), it rose from 31.9 to 46.6.
Coverage for that slow swing was only 65.6%. Overall swing-only and
combined coverage reached 89.5% and 86.2%, respectively. Correct mode
selection does not establish covariance calibration. The estimator's
oscillator still has a single 5.5 s period and fixed decay.

### Compete CSAC and CVAC through lifting entry

Start with a continuous one-orbit replay. The original default remains
scheduled CSAC with ballistic entry and instantaneous canopy deployment.

```sh
.venv-qualification/bin/python -m qualification.friendship_bank \
  --entry-models both --lifting --inflation-s 5 --blind \
  --profile-noise --trace artifacts/lift.npz
.venv-qualification/bin/python -m qualification.flight_plots \
  artifacts/lift.npz --output artifacts/lifting
```

Open `competition.png` for family probabilities and the three estimated
flow-relative coefficients. `switching.png` separates the individual
hypotheses. For a ballistic control omit only `--lifting` and use a new
trace path. To compare families on the same sensor history, vary only
`--entry-models` among `csac`, `cvac` and `both`.

- **Aerodynamics.** The baseline mixed bank has 12 hypotheses. Each family has
  constant, restoring and adaptive coefficient dynamics. The transition
  policy allocates probability by phase first and splits new entry mass
  equally between families. CSAC estimates positive drag. CVAC estimates
  a signed axial coefficient (negative for drag), transverse and cross
  coefficients in the rotating atmosphere's relative flow frame. Both
  start with axial magnitude 0.002 ± 0.0001 m²/kg. The lateral priors
  are zero ± 0.0005 m²/kg. Only same-family transfers retain coefficient
  states and their cross covariance. Canopy hypotheses remain scalar.
- **Truth.** An independent inertial integrator projects local up normal
  to the airflow, then banks lift about the flow direction with a sinusoidal
  speed schedule of amplitude 1.05 rad. Lift/drag reaches 0.22 above
  2 km/s and fades smoothly to zero at 800 m/s. `--inflation-s` ramps
  drag from capsule to canopy with a cubic smoothstep. Neither schedule
  is supplied to the filter. These are synthetic loads. Without
  `--powered`, the attitude remains scripted independently of the bank
  command, ascent prescribed and orbit circular and equatorial.
- **Sensor gates.** With `--blind`, blocks may span phase boundaries.
  Start with five samples at 10 Hz. Split between consecutive readings
  if their force magnitudes differ by more than 1 m/s² and the smaller
  is below 0.5 m/s². This uses sensor readings alone. The estimator starts in ascent
  and leaves it at or above 150 km with measured specific force at most
  1 m/s². Above 150 km, retro competes with coast when load exceeds
  0.5 m/s² or retro was dominant. Below that altitude after ascent,
  coast competes with entry, changing to entry versus canopy at 5 km.
  These are scenario-specific heuristics. The force reading helps select
  eligibility and also contributes to the update. The bank never receives
  the truth phase or event clock. The simulator still schedules sensor
  outages, and scoring assigns each block to its endpoint phase. Blind
  drag delay starts at cutoff. Scheduled delay excludes the five-second
  cutoff window. Cadence and aiding epochs also differ between runs.
- **Physical gate.** The flight study discards posterior hypotheses
  whose mean passive drag would add energy relative to the air and
  renormalizes survivors. If all fail it retains the estimate before
  that correction. This gate does not constrain every sigma point or
  model the canopy inflation transient.

With seed 41, HG1700AG58 at 10 Hz, profile tuning, five-second inflation
and scheduled EKF predictions, the lifting replay gave these entry RMS
errors from cutoff through deployment.

| Entry family | Position (m) | Velocity (m/s) | Attitude (°) |
|---|---:|---:|---:|
| CSAC | 7.483 | 3.756 | 0.097 |
| CVAC | 1.113 | 0.128 | 0.065 |
| Both | 1.109 | 0.127 | 0.065 |

In four mixed sensor-gated runs (seeds 41–44) the mean posterior CVAC
mass over entry blocks between 80 and 30 km ranged from 99.2% to 99.8%.
The seed-41 ballistic control averaged 0.027% there. All four lifting
runs reached sea level without premature canopy selection. Velocity RMS
was 0.174–0.185 m/s in entry and 1.64–1.65 m/s under canopy. The latter
includes deployment, with only steady canopy hypotheses enabled.
These trials exercise model discrimination on one synthetic trajectory.

### Plot a flight

After [quick setup](#everyday-development), record a single configuration
and render its diagnostics. Existing environments need the updated
qualification requirements for Matplotlib. Neither installed package
depends on the simulator or plotting library.

```sh
.venv-qualification/bin/python -m pip install -r qualification/requirements.txt
.venv-qualification/bin/python -m qualification.friendship_bank \
  --profile-noise --trace artifacts/flight.npz
.venv-qualification/bin/python -m qualification.flight_plots \
  artifacts/flight.npz --output artifacts/plots
```

For the rotational appendix see [Generate a combined flight report](#generate-a-combined-flight-report).
Open `artifacts/plots/flight.pdf`. The same directory contains a PNG and
an SVG per page. Pass `--pdf-only` to skip individual figures. The archive
can be plotted again without simulating the flight. Use separate filenames
for each configuration. The runner rejects `--matrix` together with `--trace`.

| Question | Figures |
|---|---|
| Where does the estimate drift? | `overview`, `trajectory`, `translation`, `errors`, `acceleration` |
| When does the bank change its mind? | `switching`, `transients`, `evidence`, `parameters` |
| How well are the sensor biases tracked? | `biases`, `bias-errors` |
| Are errors consistent with uncertainty? | `consistency`, `consistency-marginals`, `covariance`, `stability` |

For ensemble ANEES and ANIS, record independent seeds with matching
settings. The first trace supplies all single-flight pages. Two additional
pages average scores at each epoch across all supplied traces.
The renderer checks seed uniqueness, configuration and timeline alignment.

```sh
for seed in $(seq 41 48); do
    .venv-qualification/bin/python -m qualification.friendship_bank \
        --profile-noise --seed "$seed" --trace "artifacts/ensemble/$seed.npz"
done
.venv-qualification/bin/python -m qualification.flight_plots \
  artifacts/ensemble/*.npz --output artifacts/ensemble/plots
```

#### Reading the trace

Open the compressed archive with `np.load(path, allow_pickle=False)`.
Version 4 stores one row per completed navigation interval. It records
`adaptive_intervals`, `canopy_noise` and `canopy_force_floor` (zero denotes
the original load allowance). The optional `canopy_stress` field defaults
to `none` on older traces. Adaptive grids can differ across seeds.
Only combine traces with identical settings and epochs in an ensemble.
The plotter also reads versions 1–3. Version 3 added the powered flag,
truth Hamilton attitude in XYZW order and body rates in rad/s for powered
trajectories. The scripted trajectory leaves body rates as NaN.
The default mission has 7,503 blocks. Sensor truth and estimates use SI
units in the archive. All generated files under `artifacts/` are ignored.

- `error` and `covariance` use the 15 shared coordinates in order of world
  position, world velocity, local right rotation vector, accelerometer bias
  and gyro bias. Errors are truth minus posterior estimate. Simulated bias
  sums startup, drifting and flicker components. The common covariance
  includes between-mode spread. Its eigenvalues depend on the chosen units.
- `acceleration` is the inertial truth averaged over the interval.
  `imu_acceleration` uses the block's starting bias and attitude estimate.
  `model_acceleration` uses the change in fused velocity from the preceding
  posterior to the new prediction divided by elapsed time. Neither has
  a dedicated acceleration covariance in the shared state.
- `prior` and `posterior` follow `modes` in archive order before and after
  all corrections. `force_log_likelihood` and `force_nis` describe the
  specific-force observation alone. `parameters` and `parameter_std` use
  axes of time, mode and parameter (drag, body thrust X/Y/Z, mass,
  and since version 2 the V/T/C coefficients). With `--competing-canopy`
  the last axis also includes wind and swing states. Use `parameter_names`
  for column labels when present.
  Missing observations and inactive parameter values use NaN.
- `pv_white` and `star_white` are Cholesky-whitened pre-update innovations.
  Their squared lengths give NIS. The star prior includes any same-epoch
  position and velocity fix. Autocorrelation omits pairs that span outages.
  Shading there is the approximate white-noise range ±1.96/√N.
- NEES uses the posterior error and corresponding marginal or joint
  covariance. For n independent flights and d dimensions the pointwise
  reference band uses the 2.5% and 97.5% chi-square quantiles with nd
  degrees of freedom divided by n. Mixtures can be non-Gaussian and times
  are correlated. Isolated excursions are expected.

### How the bank uses the IMU

The bank shares initialization, sensor streams and outage rules with
the [single ESKF](#continuous-friendship-7-imu-reconstruction). Each method
uses the same seeded history. The bank composes bias-corrected body rotations
in order and rotates each accelerometer increment into the block's starting
axes. The scheduled bank predicts once per second and in half-second
blocks under canopy at the default rate. In scheduled runs partial blocks
are flushed at every phase boundary. Aiding uses the first block endpoint
reaching each deadline, so fix times can differ from the single ESKF.
By default the equivalent held rate and force
approximate the block dynamics. Noise uses the block duration and omits
preintegration cross-correlations.

- Ascent uses specific force directly for translation, with no second
  accelerometer correction. Coast predicts central gravity and checks
  measured specific force against the bias.
- Coast and retrofire compete during braking and for five seconds after
  cutoff. The burn mode estimates body thrust and changing mass.
- By default, three capsule and three canopy drag hypotheses use
  constant, restoring and adaptive coefficients. The body-frame force
  residual uses each mode's drag estimate. An additional standard deviation
  of 0.03 m/s² plus 5% of measured magnitude allows for comparing a block
  mean with an endpoint load. The canopy models use four RK4 substeps.
- By default, phase windows and sampling cadence are scheduled. Within return windows
  the bank uses estimated altitude to select competing models. Elapsed-time
  switching rates are 0.02/s for phases and 0.04/s for drag. A detection
  requires at least 90% posterior mass across the target phase's modes.
  Drag delay starts after the five-second cutoff window. A missing
  detection is null. These timings measure discrimination within windows.

Each phase records time-weighted RMS position, velocity and attitude at
block ends. Acceleration RMS compares the bias-corrected inertial estimate
before correction against truth averaged over the same interval. It
measures reconstruction from the IMU, not the predicted aerodynamic load.
`pv_nis` scores the last six-component fix before its update. `pv_nees` and
`attitude_nees` score the phase-end posterior. Each is a single sample.
Use independent seeds before interpreting consistency statistically.

### Integrated flight results

Using imu-error-model 0.1.4, all eight one-orbit predictions at seed 41
detected ignition and cutoff in 1 s each, drag after 787 s and canopy
after 0.5 s. No run selected canopy early. Each full/root pair agreed
within 1e-6 on every reported numeric phase score. These are paired
comparisons on one sensor history. The three-orbit EKF endurance run
also reached sea level, with drag detection after 808 s.

Largest phase RMS errors for the one-orbit EKF prediction at seed 41,
with the same tuning and 10 Hz sampling throughout. Each column takes
its own maximum across the five phases.

| Profile | Position (m) | Velocity (m/s) | Attitude (°) | Acceleration (m/s²) |
|---|---:|---:|---:|---:|
| hg1700ag58 | 1.266 | 0.153 | 0.332 | 0.067 |
| ADIS16470 | 1.269 | 0.154 | 0.348 | 0.071 |
| ICM-42688-P | 1.280 | 0.164 | 0.351 | 0.110 |
| sbg_pulse_40 | 1.267 | 0.153 | 0.339 | 0.067 |

### Profile covariance and paired flights

Add `--profile-noise` to use the instrument's reported statistics and
first-order block preintegration together. Keep the default fixed tuning
for a control or for the noise-free `ideal` profile. The profile path
requires positive definite active priors and force observation noise.

[Preintegration](_preintegration.py) converts output increments to SI,
uses startup bias covariance once and propagates each sample's joint
increment and bias innovation covariance. The 15 error coordinates are
position and velocity in the starting axes, right attitude error and both
body biases. During ascent, the bank uses integrated displacement, impulse
and their bias sensitivities. It rotates the translation covariance and
cross terms into world axes. Later phases only inject the attitude and
bias block because specific force becomes a measurement.

The force reading shares noise with the prior. For each active mode with
prior covariance P, reading covariance R and state/reading noise cross
covariance C, solve for D = Cᵀ P⁻¹ using Cholesky factors. The EKF uses
H + D and R − D C with the original innovation. The independent air-load
allowance and motion process noise remain in place.

This approximates colored bias innovations as additive walks. The bank
still uses an equivalent held gyro rate for prior attitude and gyro bias
sensitivity. It omits within-block gyro noise acting on modeled thrust.
Root prediction materializes P before adding the integrated noise.
The [increment replay test](tests/test_preintegration.py) checks the joint
linearization against SciPy finite differences including a partial sample.

Repeat the paired one-orbit EKF study at 10 Hz from the repository root.

```sh
for seed in $(seq 41 64); do
    .venv-qualification/bin/python -m qualification.friendship_bank --seed "$seed"
    .venv-qualification/bin/python -m qualification.friendship_bank \
        --seed "$seed" --profile-noise
done > /tmp/paired-flights.jsonl
```

Each cell shows fixed → profile means over 24 seeds with hg1700ag58 and
imu-error-model 0.1.4. Average the per-flight scores within each phase
and tuning group. The comparison changes both integration and tuning.

| Phase | Attitude RMS (°) | Acceleration RMS (m/s²) | Last PV NIS | End PV NEES | End attitude NEES |
|---|---:|---:|---:|---:|---:|
| Ascent | 0.238 → 0.085 | 0.0646 → 0.0301 | 6.03 → 5.81 | 5.39 → 4.85 | 1.41 → 1.90 |
| Coast | 0.294 → 0.072 | 0.0042 → 0.0015 | 6.62 → 6.62 | 3.43 → 3.43 | 1.65 → 2.16 |
| Retrofire | 0.271 → 0.057 | 0.0138 → 0.0035 | 5.81 → 5.74 | 4.90 → 4.87 | 2.47 → 1.85 |
| Entry | 0.311 → 0.070 | 0.0749 → 0.0197 | 5.70 → 5.70 | 4.81 → 4.81 | 1.71 → 2.68 |
| Chute | 0.297 → 0.070 | 0.0476 → 0.0190 | 6.07 → 6.07 | 2.76 → 2.77 | 2.55 → 2.30 |

Profile tuning with preintegration reduced both attitude and acceleration
RMS in each of the 120 matched phase comparisons. The five phases in a
flight share one sensor history.

All 48 flights detected ignition and cutoff in 1 s each and deployment
in 0.5 s without early canopy selection. Drag delays ranged from 309 to
817 s. For a d-dimensional score the unadjusted 95% Gaussian reference
interval uses chi-square quantiles with 24d degrees of freedom divided by
24. All PV NIS means fall within 4.69–7.46. Coast and chute PV NEES
remain low. Profile attitude NEES falls below 2.10–4.06 during ascent
and retrofire despite lower RMS errors. Mixture posteriors, correlated
phases and multiple comparisons limit calibration claims.

At seed 41 the largest phase attitude RMS with profile tuning was 0.095°
for hg1700ag58, 0.242° for ADIS16470, 0.238° for ICM-42688-P and 0.122°
for sbg_pulse_40. Only hg1700ag58 received the 24-seed comparison.

## Continuous Friendship 7 IMU reconstruction

After [quick setup](#everyday-development), start with the
[one-orbit replay](friendship_imu.py). It includes the entire ascent,
retrofire, entry and parachute descent. Use three orbits for endurance.

```sh
.venv-qualification/bin/python -m qualification.friendship_imu
.venv-qualification/bin/python -m qualification.friendship_imu \
  --orbits 3 --hz 10 --profile hg1700ag58 --seed 41
```

The default samples the packaged HG1700AG58 estimate at 10 Hz with
seed 41. Choose any [packaged profile](#packaged-imu-profiles) and an
integer frequency of at least 2 Hz. Rate selection is independent of
the profile's nominal bandwidth. For a faster smoke test use `--hz 2`.
The IMU and 15-state ESKF advance together at every sample. There is
no preintegration or filter restart. On one local run, shortening the
coast from three orbits to one reduced the interval count from 178,918
to 72,725 and elapsed time from 30.4 to 12.7 seconds.

To consume measurements without running the estimator, iterate over
`samples(Mission())` from `qualification.friendship_imu`. The stream
retains only coarse phase knots and the current interval. A phase can
end with a partial interval. Use each sample's `dt` in seconds.
`gyro` (rad/s) and `force` (m/s²) are expressed in the starting body
axes. Truth position, velocity and body-to-inertial rotation refer to
the end of the interval. The inertial acceleration reference is the
velocity change divided by elapsed time.

- The synthetic ascent includes a 500 m cross-track excursion. Circular
  coast is analytic. During the return, cubic Hermite interpolation joins
  the reference solver's position and velocity knots within each phase.
  Prescribed multi-axis rotations include ascent oscillations, orbital
  slews, roll about the braking axis, entry motion and canopy swing.
  This is a kinematic stress study without rigid-body torque integration.
- One sensor realization spans the flight. The simulator receives velocity
  increments with trapezoidal gravity removed. Ideal coast specific force
  is zero despite substantial gravitational acceleration. The estimator
  computes central gravity from its own predicted midpoint position.
  Filter tuning stays fixed across profiles.
- Synthetic position and velocity fixes arrive at 1 Hz with a 60 s gap
  per orbit starting 600 s into each lap. Independent absolute attitude
  fixes arrive every 2 s with a 30 s gap starting 600 s into entry.
  Each fix is generated at the first sample reaching its scheduled time.
  These are synthetic aids, not historical sensor records.

Time-weighted RMS errors for the default flight with imu-error-model 0.1.4.
Acceleration is reconstructed before correction. Other errors use the
estimate after available updates.

| Phase | Samples | Attitude | Acceleration (m/s²) | Position (m) | Velocity (m/s) |
|---|---:|---:|---:|---:|---:|
| Ascent | 4,000 | 0.264° | 0.062 | 1.233 | 0.153 |
| Coast | 53,097 | 0.303° | 0.007 | 1.370 | 0.087 |
| Retrofire | 360 | 0.296° | 0.014 | 0.965 | 0.097 |
| Entry | 12,975 | 0.331° | 0.029 | 1.189 | 0.108 |
| Chute | 2,293 | 0.266° | 0.031 | 1.285 | 0.141 |

The older scheduled IMM studies below use separate coarse measurements.
They retain three orbits by default for historical comparisons. Both
accept `--orbits 1` or `--orbits 2` to shorten the coast. Shorter runs
truncate the scheduled orbital outages and change subsequent sensor draws.

```sh
.venv-qualification/bin/python -m qualification.friendship --orbits 1
.venv-qualification/bin/python -m qualification.friendship_ensemble \
  --orbits 1 --case continuous --trials 1
```

## Synthetic Friendship 7 replay

After [quick setup](#everyday-development), run the [mission](friendship.py).

```sh
.venv-qualification/bin/python -m qualification.friendship --seed 41
```

One continuous IMM carries the estimate from the surface to sea-level
crossing. The JSON gives posterior vector RMSE, endpoint probabilities,
outages and the retrofire mode's thrust and mass estimates at cutoff.
[NASA's Friendship 7 account](https://www.nasa.gov/mission/mercury-atlas-6-friendship-7/)
provides the historical sequence and three-orbit framing. The trajectory,
timings, forces, observations and transition schedule are synthetic.
Use this as a regression fixture. Historical telemetry, Earth oblateness,
weather, staging transients and parachute inflation are outside its scope.

| Phase | Truth | Available hypotheses |
|---|---|---|
| Ascent | 400 s smooth climb to 200 km, increasing angular rate | Prescribed thrust with drag, or coast |
| Coast | Three circular two-body laps, 270 epochs with 33 missing fixes | Scheduled coast only |
| Retrofire | 36 s tangential braking with mass loss | Estimated thrust and mass, or coast |
| Entry | Unpowered inertial integration with drag | Coast or capsule after a five-second cutoff window |
| Chute | Higher drag from the first epoch below 3 km to sea level | Capsule or canopy below 5 km estimated altitude |

The ascent commands come from the prescribed trajectory. During descent
the simulation changes sampling cadence with altitude. Eligibility uses
the estimated altitude. A scheduled candidate pair allows a 1% switch
per sample in each direction. A mode leaving the active set distributes
its mass evenly among the available modes. Cutoff keeps retrofire and
coast in competition for five seconds. A lone eligible hypothesis has
probability one by construction. This is a scheduled filter with
measurement-based discrimination within windows, so endpoint weights
alone do not establish autonomous phase recognition.

The synthetic gyro is exact. Each available fix supplies independent
world position and velocity errors of 3 m and 0.15 m/s per component.
The filter integrates RK4 sensitivities. Reference return motion uses
SciPy DOP853 with the same tabulated density profile and a sea-level
root solve. A constant-density extension to −1 km accommodates intermediate
stages and near-surface estimation errors. Both paths assume rigid
atmospheric rotation. This shared environment limits the ability to
detect atmospheric modeling error.

Retrofire starts with body y thrust −4,950 N and mass 1,510 kg in the filter,
versus −5,000 N and 1,500 kg in truth. Both consume 1 kg/s. Seed 41 yields
about −4,974 N and 1,461 kg at cutoff against −5,000 N and 1,464 kg.
Only the ratio is directly measured through acceleration. The reported
marginal standard deviations are conditional on the chosen prior and
model. One replay cannot establish statistical calibration.

### Paired IMU and return sensitivity study

Run the [ensemble](friendship_ensemble.py) from the same checkout.
The second command reproduces just pair 1 (zero-based).

```sh
.venv-qualification/bin/python -m qualification.friendship_ensemble \
  --seed 41 --trials 4
.venv-qualification/bin/python -m qualification.friendship_ensemble \
  --seed 41 --first-trial 1 --trials 1
```

Both arms run the full flight with independent random streams for the IMU,
fixes, density, retro thrust and mass. Each pair shares sensor draws by
sample index. Different return trajectories can change sample times and
counts. The varied arm independently draws uniform truth offsets once per
flight, scaling post-burn density by ±5%, changing retro thrust by ±50 N
and initial mass by ±10 kg. The prescribed ascent and filter stay fixed.
The paired comparison measures combined sensitivity. It cannot isolate
the effect of any one parameter.

The synthetic IMU samples once per propagation interval, including outages.
Per-axis gyro and accelerometer turn-on standard deviations are 1e-5 rad/s
and 0.02 m/s². Random-walk increments use 1e-8 and 5e-5 in the respective
rate units times √dt, white errors use 2e-5 and 0.01 divided by √dt
(dt in seconds). These are illustrative settings. Gyros drive attitude
throughout. The force-driven translation models use accelerometer readings
as independent observations only during coast, braking and the five-second
cutoff window. Ideal specific force is zero on circular coast. Elsewhere
we subtract trapezoidal gravity from the truth velocity increment.
The burn hypothesis averages thrust over the changing mass. The coast
hypothesis predicts zero specific force before bias.

Read `delays_s` as time to first posterior probability ≥0.9 from the start
of each window. Ignition and cutoff target retro and coast respectively.
Drag timing starts after the cutoff window and ends when coast becomes
ineligible. Deployment timing starts at true canopy opening. A miss is
`null`. The report also flags premature canopy selection. Scheduled orbital
coast earns no detection credit. These delays depend on availability and
sampling cadence.

Each phase contributes its last fix per independent flight. Joint position
and velocity NIS uses the fused prior after any IMU correction, before either
fix component, including cross-covariance. Posterior NEES uses the joint
six-dimensional translation block and separately the three-dimensional
local attitude error. The 95% chi-square bands are Gaussian references for
trial means. IMM mixtures, shared draws across arms and correlated phases
limit interpretation. Do not pool arms or phases as independent trials.

With seed 41 and four pairs, all eight flights selected braking and cutoff
in 1 s and canopy in 0.5 s, with no early canopy selections. Drag took
770–810 s. Mean translation NEES at entry end and landing rose from
5.12 and 6.87 to 76.57 and 294.97 (expected 6). Attitude NEES fell below
the reference band at ascent end, entry end and landing in both arms.
This small run exposes overconfidence in translation under model mismatch.
Successful switching alone does not qualify the covariance.

### Effective drag comparison

Run each model with the same seed and trial indices. Each command produces
one JSON report containing nominal and varied flights.

```sh
for model in fixed constant ou; do
  .venv-qualification/bin/python -m qualification.friendship_ensemble \
    --seed 41 --trials 12 --drag "$model" > "/tmp/flight-$model.json"
done
```

The default `fixed` keeps the original force laws. Both estimators start
each incoming capsule or canopy hypothesis with its own nominal drag
factor and 5% prior standard deviation. Self transitions carry the joint
posterior. The reported `drag_coefficient` belongs to the truth-labelled
mode at the phase endpoint. It is absent from the shared navigation
marginal and is null for unestimated coefficients. Here an effective drag
factor absorbs the density scale because the observations constrain their
product.

The `constant` estimate changes through correction and IMM mixing. The
`ou` option adds a weak interior rate of 1/3600 s⁻¹ within ±5% of the
nominal factor and 0.2 s⁻¹ on either side. The equilibrium is nominal.
Diffusion spectral density is (0.0005 × nominal factor)² per second.
These are illustrative choices. The interval matches the simulated
density envelope. The filter receives no per-flight truth draws.

The model follows *Class-Conditioned Kinematic Feature Filter Banks*,
v09 incremental evidence, §3, equations (3.1)–(3.7), supplied with the
kinematic sandbox study. The [scalar implementation](../packages/quatops-estimation/src/quatops_estimation/parameters.py)
uses the mean-crossing approximation and differentiates the split flow.
The two rates describe regions of parameter space within a single mode.
They add no discrete IMM hypotheses.

Seed 41, indices 0–11, varied return conditions, 12 flights per row.
Position is the mean of endpoint Euclidean errors.

| Model | Entry PV NEES | Landing PV NEES | Landing PV NIS | Landing position (m) |
|---|---:|---:|---:|---:|
| Fixed | 48.65 | 181.90 | 7.77 | 3.73 |
| Estimated constant | 3.73 | 3.01 | 5.06 | 0.52 |
| Piecewise OU | 3.83 | 3.18 | 5.09 | 0.58 |

The 95% reference interval for each six-dimensional mean is 4.20–8.11.
Both estimators reduced error but landed below the NEES band. Nominal
landing NEES was 3.98, 4.07 and 4.34 respectively. All 72 flights
detected ignition and cutoff in 1 s and deployment in 0.5 s, with no
early canopy selections. Drag timing ranged from 700 to 810 s.

Use the constant estimate as a starting point for persistent offsets.
The simulation holds each draw constant. It does not establish how the
models rank with changing drag or repeated outliers. The [excursion test](../packages/quatops-estimation/tests/test_parameters.py)
isolates the effect of an unexpected braking measurement.

### Changing canopy drag

Use `--profile` to compare all five estimators on the same varied flights.
Use `--drag` separately for the nominal versus varied study above. To
replay a single triplet add `--first-trial 2` and set `--trials 1`.

```sh
for profile in cyclic pulse sustained; do
  .venv-qualification/bin/python -m qualification.friendship_ensemble \
    --profile "$profile" --seed 41 --trials 8 > "/tmp/canopy-$profile.json"
done
```

Each flight keeps the original density, thrust and mass draws. Only the
truth model sees the additional multiplier on canopy drag. After 40 s
under canopy, `cyclic` applies a ±4% sinusoid with an 80 s period,
`pulse` increases drag by 15% for 40 s, and `sustained` keeps that
increase until landing. Use `steady` as a control. These synthetic
changes exercise a deliberately misspecified ±5% OU interval.

The `tracking` fields average per-flight scores over 320 half-second
intervals ending at canopy ages 40.5 through 200 s. Drag error is relative
to the instantaneous effective factor including density, evaluated at
the end of the forcing interval before any jump. The fixed model uses
the configured factor. Estimated values are conditional on the canopy
mode. Navigation errors use the fused estimate. `outside_s` counts time
outside the assumed band, which can be justified when truth moves.

The three original baselines used seed 41, indices 0–7, 72 complete
flights. Each row compares mean position RMSE in meters and mean joint
position/velocity NEES at 120 s.

| Profile | Fixed RMSE | Constant RMSE | OU RMSE | Fixed NEES | Constant NEES | OU NEES |
|---|---:|---:|---:|---:|---:|---:|
| Cyclic | 3.64 | 1.62 | 1.19 | 210.87 | 50.38 | 16.71 |
| Pulse | 8.29 | 4.42 | 3.89 | 439.37 | 82.15 | 64.95 |
| Sustained | 19.89 | 6.54 | 12.47 | 4169.06 | 383.88 | 1664.30 |

For the pulse, recovery requires ten consecutive post-pulse readings
within 1% of true effective drag. The clock stops at the tenth reading.
OU reached this criterion in 8/8 flights (median 82.75 s after the pulse),
the constant estimate in 0/8 and fixed drag in 3/8. Fixed drag can meet
the criterion by coincidence when the original density offset is small.
A null delay means no qualifying run by 200 s or a non-pulse profile.

All three models exceeded the six-dimensional NEES reference band
(3.84–8.63) at 120 s. At the end of the pulse, OU NEES was 716.89
versus 340.14 for the constant estimate. Recovery can mask a large
transient error. For sustained mismatch the restoring force repeatedly
opposes real evidence. Check bounds against the operating regime before
using this prior. Eight trials per case give preliminary comparisons.

### Interacting drag hypotheses

The [profile commands](#changing-canopy-drag) also run `adaptive` alone
and `imm` on the same varied flights. To compare nominal and varied
returns under the IMM alone, use the following command.

```sh
.venv-qualification/bin/python -m qualification.friendship_ensemble \
  --drag imm --seed 41 --trials 1
```

The IMM uses three hypotheses for capsule drag and three for canopy
drag. Each triplet combines the estimated constant, the original piecewise
OU and a faster adapting OU. The adaptive hypothesis has zero interior
drift, an exterior rate of 0.002 s⁻¹ and diffusion spectral density
(0.03 × nominal factor)² per second. These are illustrative fixed
settings. Measurements update the mode probabilities. The filter never
receives the disturbance profile or change times.

Phase transition odds stay the same. Incoming mass from another phase
splits equally across its three destinations. Within a phase, 98% of
the retained mass stays with its source hypothesis and 2% redistributes
uniformly per sample. Each triplet uses one [shared state group](../packages/quatops-estimation/docs/imm.md#share-a-learned-parameter-across-hypotheses).
Switching dynamics within a triplet preserves the learned coefficient
and correlations. Switching physical phases initializes a fresh prior.

The navigation estimate includes all active hypotheses. Detection uses
the sum of probabilities within a phase. For scoring, `drag_weights` and
the weighted `drag_coefficient` are conditional on the truth-labelled
phase. See each trial's `canopy` checkpoints at 42, 80, 82 and 120 s.

The additional 48 flights used the same seed 41 and indices 0–7 as
the original baselines. Position is the mean per-flight RMSE in meters.
Drag is the mean relative RMSE in percent. NEES is for joint position
and velocity at canopy age 120 s.

| Profile | Adaptive position | IMM position | Adaptive drag | IMM drag | Adaptive NEES | IMM NEES |
|---|---:|---:|---:|---:|---:|---:|
| Cyclic | 0.689 | 0.698 | 1.616 | 1.318 | 3.67 | 3.50 |
| Pulse | 0.686 | 0.675 | 1.833 | 1.362 | 3.73 | 3.35 |
| Sustained | 0.681 | 0.659 | 1.629 | 0.986 | 3.66 | 3.14 |

The adaptive hypothesis alone met the pulse recovery criterion twice
in eight flights. The IMM met it in all eight, with a median delay of
16.5 s (8–28.5 s). Average conditional adaptive probability rose to
97.9% at 42 s, fell to 6.4% at 80 s and reached 69.0% at 82 s. The
constant model held 90.9% at 80 s, retaining the learned offset.
The IMM spent about 159.6 of 160 s outside the assumed band during
sustained mismatch. Here the true effective coefficient was also
outside the band, so enforcing a hard limit would introduce bias.

Both new approaches fell below the nominal NEES band at 120 s.
The IMM tracked effective drag better in these trials, while standalone
adaptive had slightly lower cyclic position error. These short studies
do not establish covariance calibration or universal tuning.

### Alpha qualification with elapsed-time switching

For continuous-time cases, independent Poisson events redraw a phase
uniformly among eligible phases and a hypothesis uniformly within the
current phase. A phase redraw also redraws the hypothesis. A clock with
intensity r has event probability 1 − exp(−r Δt) during an interval.
This closed form composes across intervals while eligibility stays
fixed. When a phase becomes unavailable its mass immediately redistributes
across eligible phases. Availability remains scheduled or altitude-based.

Run the full pulse mission, then compare the same first six trial
indices under each setting. The CLI defaults to four trials and seed 41,
so pass the study settings explicitly.

```sh
py=.venv-qualification/bin/python
"$py" -m qualification.friendship_ensemble --case continuous --seed 1907 \
  --trials 24 > /tmp/continuous.json
for case in discrete continuous slow sparse low-noise; do
  "$py" -m qualification.friendship_ensemble --case "$case" --seed 1907 \
      --trials 6 > "/tmp/matched-$case.json"
done
"$py" -m qualification.filter_methods --seed 1907 --trials 256 --allocations
"$py" -m qualification.fusion --scenario outage --scenario fault --trials 12 \
  --seed 1907 --table
```

The 24 independent continuous-time flights detected all four
transitions, with no premature canopy selections. All met the pulse
recovery criterion, with median delay 17 s. Mean position RMSE during
the 160 s scoring window was 0.695 m. The six-dimensional 95% reference
band for each checkpoint mean is 4.69–7.46.

| Canopy age | Position and velocity NEES | Position and velocity NIS |
|---|---:|---:|
| 42 s | 4.24 | 4.54 |
| 80 s | 2.79 | 5.28 |
| 82 s | 4.45 | 4.86 |
| 120 s | 4.06 | 5.07 |

All four NEES means fall below the band. The navigation covariance
remains conservative in this synthetic setting. These checkpoints share
trajectories. Treat the bands as diagnostic references, especially for
mixtures, and avoid pooling successive observations as independent draws.

The matched sensitivity comparison below uses only indices 0–5. The
continuous baseline refreshes phases at 0.02/s and hypotheses at 0.04/s.
It uses CWCA intensity 0.005 m²/s³ for the air modes. Sparse fixes withhold
alternate observations during the first 200 s under canopy, preserving
the 0.5 s propagation cadence and the random draws. The reported 120 s
checkpoint includes a correction in every case.

| Case | Single change from continuous | Mean position RMSE (m) | Mean drag RMSE (%) | 120 s NEES |
|---|---|---:|---:|---:|
| continuous | Baseline | 0.641 | 1.346 | 4.83 |
| discrete | Original per-sample switching | 0.640 | 1.353 | 4.82 |
| slow | Hypothesis refresh 0.01/s | 0.638 | 1.390 | 4.80 |
| sparse | Canopy fixes at 1 Hz | 0.855 | 1.787 | 3.37 |
| low-noise | Air CWCA intensity 0.0025 m²/s³ | 0.586 | 1.331 | 4.04 |

All six flights recovered in each case. Keep the baseline settings until
a larger independent comparison supports retuning.

In the separate 256-draw turning benchmark, terminal velocity NEES means
were 3.087–3.097 across EKF, CKF, UKF and Davis hybrid, in both full
and square-root forms (reference 2.707–3.307). On this Python 3.12
checkout median cycle times ranged from 760 to 2,051 μs. The optional
allocation pass measured 23,018–73,897 peak traced bytes in a separate
warmed cycle. This excludes untraced native allocations. Timings are
machine-specific and do not establish a speed advantage for either form.

Across the separate 12-trial outage and spike studies, all five methods
(including IMM) rejected all injected spikes and rejected no valid
measurements. Full-state NEES means ranged from 15.704 to 17.106
(reference 12.062–18.254). These results cover simulated data only.

## Orbital coast

After [quick setup](#everyday-development), replay three synthetic laps.

```sh
.venv-qualification/bin/python -m qualification.orbital_coast \
  --seed 41 --trials 64
```

The [study](orbital_coast.py) adapts the 7,000 km semimajor axis,
eccentricity 0.04, 90 samples per period and missing sample indices
80–99 and 175–187 from the [Notes coast example](https://github.com/sheepfling/Notes/blob/f8a00ddf9645a16b984b7f6b51c12429803a3671/examples/state-estimation/orbital_coast.py).
It uses SI units, a period derived from μ, an independent Gaussian PV
prior (1 km and 10 m/s per axis) and 1 km per-axis position readouts.
Each trial shares its prior and fixes across all three lanes. The
[force equations](../packages/quatops-estimation/src/quatops_estimation/forces.py)
follow the inertial sign and unnormalized J₂ conventions of
[Filter-Hub gravity fields](https://github.com/sheepfling/Filter-Hub/blob/ed80c8ba33ceca5d279b57993047d1503109b9b9/src/gaussian_filter_study/gravity_fields.py).
The [independent tests](../packages/quatops-estimation/tests/test_forces.py)
check potential gradients, energy, angular momentum and eccentric-orbit
covariance against a separate numerical integration.

The coast reference solves Kepler's equation at each sample. Gravity uses
four RK4 substeps per fix interval without J₂ or process noise. The two
kinematic controls use `FreeChain`. In QuatOps the **driver** names
are CWCA for persistent velocity and CWCJ for persistent acceleration.
Given orbital acceleration scale a = μ/r² at the semimajor axis and mean
motion n, the respective spectral densities are a²Δt and (an)²Δt.
The acceleration state starts at zero with per-axis standard deviation a.
These are heuristic scales, independent of the held-out measurements.

With 64 trials and seed 41, gap-only prior 3D position RMSE was 2,856 km
for persistent velocity, 1,427 km for persistent acceleration and 478 m
for central gravity. The aided column includes the first prediction after
each outage, before correcting it. This is a matched two-body experiment
with simulated fixes. It cannot qualify an ephemeris or establish performance
on historical flight data.

## Aerospace prediction benchmark

After the [quick setup](#everyday-development), compare four prediction rules
on the same continuous synthetic flight. The first command is a smoke test.
The second produces a local JSON report for analysis.

```sh
.venv-qualification/bin/python -m qualification.aerospace_benchmark --trials 1 --table
.venv-qualification/bin/python -m qualification.aerospace_benchmark \
  --trials 64 --seed 2027 > aerospace.json
```

Replay one history with `--seed 2027 --first-trial 7 --trials 1 --table`.
In Python, `qualification.aerospace_benchmark.compare` accepts an
`algorithms` sequence to narrow the comparison.

### Scope and provenance

The [Friendship 7 study guide](https://github.com/sheepfling/Notes/blob/f8a00ddf9645a16b984b7f6b51c12429803a3671/notes/state-estimation/mercury-engineering.md)
scores a synthetic three-orbit coast. It describes launch and recovery
schematically. Its [coefficient persistence experiment](https://github.com/sheepfling/Notes/blob/f8a00ddf9645a16b984b7f6b51c12429803a3671/examples/state-estimation/persistence_lab.py)
is a separate linear bench. We borrow the phase sequence, paired readouts
and missing-fix idea. This short local experiment uses **no Mercury flight
data or orbital propagation**. Its timings, external forces, outages and
switches are synthetic.

[Filter-Hub A08–A12](https://github.com/sheepfling/Filter-Hub/blob/ed80c8ba33ceca5d279b57993047d1503109b9b9/experiments/atlas_aero_environment.py)
supplies starting values for density, speed components, the decay law and
coefficient scales. Here air-relative velocity evolves with the forces
in still air. Truth uses SciPy DOP853 with independently evaluated loads.
The filters use their own RK4 dynamics.

### Flight and scoring

Start at (36, 22, 0) m/s. Each phase lasts twelve 0.1 s steps. Density
is constant within each step. Velocity and estimates carry across boundaries.

| Phase | Density in kg/m³ | External acceleration in m/s² | Air load | Velocity fix |
|---|---|---|---|---|
| Boost | 1.2 exp(−t/5) at step start | (1, 0, 4) | Drag | Every step |
| Coast | 0 | (0, 0, −2) | None | None |
| Entry | Equal steps from 0.1 to 1.2 | (0, 0, −2) | Drag plus transverse and climb | Every step |
| Recovery | 1.2 | (0, 0, −2) | Drag | Every step |

The drag coefficient is 0.002 m²/kg. Entry adds 0.0012 and 0.0008 m²/kg
along the VTC transverse and cross axes with world z as reference.
Both models receive the environment. Neither receives the transverse
switch. CSAC and CVAC start with drag standard deviation 0.00032 m²/kg.
CVAC starts with zero lateral coefficients and standard deviations of
0.0012 m²/kg. The equal-weight IMM switches with probability 0.03 each
step. Only mode entry restores that mode's coefficient prior. Self-transitions
retain coefficient estimates. A fixed CVAC can therefore become confident
in an obsolete load. With no observations, weights evolve solely through
the transition matrix.

- Each trial shares one noisy initial estimate and the same 0.05 m/s
  per-axis velocity errors across all twelve combinations. Updates use
  the same linear world velocity sensor. This tests translation and
  coefficient adaptation. Attitude is uncoupled.
- RMSE pools pre-update 3D velocity errors within a phase. The terminal
  scores use one sample per trial. NEES uses posterior velocity covariance.
  NIS uses the predicted velocity covariance plus readout variance. Coast
  NIS is absent. IMM scores use the moment-matched mixture including
  between-mode spread. Gaussian 95% ranges are diagnostic for these
  deliberately switching, potentially misspecified models.
- The report includes mean final CVAC probability, peak posterior velocity
  covariance condition number and median milliseconds per phase for bank
  prediction and correction. Every posterior velocity covariance must pass
  Cholesky factorization. Timing excludes truth, environment setup and
  scoring. Rule order rotates by trial.
- Full CKF propagates 32 CSAC and 36 CVAC points. UKF reuses the nominal
  prediction for its central point. Davis hybrid propagates 8 and 12
  points because velocity and coefficients form the nonlinear subspace.
  Compare the measured times separately from the reduction in cloud size.

### Interpreting the reference run

With seed 2027 and 64 trials starting at zero, Davis hybrid gave the
following pre-update velocity RMSE in m/s. The last column is the mean
CVAC probability after the final update or coast prediction.

| Phase | CSAC | CVAC | IMM | P(CVAC) |
|---|---:|---:|---:|---:|
| Boost | 0.0577 | 0.0879 | 0.0616 | 0.014 |
| Coast | 0.0325 | 0.0463 | 0.0332 | 0.269 |
| Entry | 0.7022 | 0.4986 | 0.0829 | 0.990 |
| Recovery | 1.0669 | 0.3137 | 0.0867 | 0.016 |

The fixed CSAC was most accurate early. Switching helped most after
the abrupt load change. All four IMM predictors agreed on entry RMSE
to four decimal places. The nominal 95% range for each three-axis mean
was 2.43–3.63. Hybrid IMM velocity NEES was inside that range throughout.
Its terminal NIS was low at boost (2.12), entry (2.41) and recovery (2.24).
Check mixture spread and coefficient reset assumptions before treating
these innovations as calibrated. Rank or conditioning checks alone cannot
detect this issue. The very large late fixed-model errors are specific
to the constant-coefficient assumption and the imposed load switches.

## Aerospace mode switching

After running `python3.12 -m scripts.ci qualification`, run

```sh
.venv-qualification/bin/python -m qualification.aerospace_imm \
  --seed 2027 --trials 100
```

The [study](aerospace_imm.py) compares CSAC, flow-relative CVAC and their
interacting pair. Each trial shares one noisy initial estimate and identical
10 Hz velocity measurements with 0.05 m/s standard deviation per axis.
Each fixed model estimates its coefficients independently for the entire
run. The IMM starts evenly weighted and assigns 3% switch probability per
step in either direction. On entry, its destination reinitializes coefficients
around the straight-flight prior. This reset helps adaptation after the
fixed CVAC filter has become confident in a small transverse coefficient.

Truth starts at 24 m/s along world x, in still air at 1 kg/m³ with balanced
external forces. Each phase lasts two seconds. With speed s and heading ψ,
the analytic trajectory integrates ds/dt = −0.01 s² and dψ/dt = T s.
T changes from zero to 0.012 then back to zero, in m²/kg. Heading here means
velocity direction. Body attitude stays fixed and gyro noise is zero.

The report gives pre-update velocity vector RMSE over each phase and the
mean posterior CVAC probability at its final sample. This tests adaptation
to a prescribed lateral load. CVAC also represents straight drag, so the
posterior depends on the priors and transition matrix. The trial does not
test aerodynamic moments, attitude tracking or field calibration.

## Inertial navigation

The [ESKF](../packages/quatops-estimation/src/quatops_estimation/eskf.py)
specializes [Solà (2017), §§5.4 and 6](https://arxiv.org/pdf/1711.02508v1#page=57)
to a known gravity vector. Dropping the three gravity errors leaves 15
coordinates. The quaternion remains a unit Hamilton wxyz nominal state.

| Error coordinates | Frame | Propagation |
| --- | --- | --- |
| 0–2 position | World | Velocity error drives position error. |
| 3–5 velocity | World | Local attitude error rotates corrected specific force. Body accelerometer bias error enters with negative sign through the body-to-world rotation. |
| 6–8 angle | Local body | The inverse incremental rotation transports the local error. Gyro bias error enters with negative sign. |
| 9–11 accelerometer bias, 12–14 gyro bias | Body | Independent isotropic random walks. |

Both methods advance the nominal state with (260), including half the
acceleration times the squared interval in position. The default covariance
uses (261)–(269), which omit second-order position couplings. Sensor noise
impulses have variance `sample_std² dt²` and bias increments have variance
`walk_std² dt`. Van Loan freezes the continuous dynamics and integrates
process noise and its cross-covariances. Its sensor intensity is
`sample_std² dt`. It introduces position correlations within the step.
Neither method integrates the nonlinear nominal rotation throughout a step.

Observations select the corresponding three error coordinates. Attitude
residuals use local boxminus. After Joseph correction, inject all five
blocks and transport the angle rows and columns with the SO(3) right
Jacobian, whose first-order approximation is (294). The [independent
tests](../packages/quatops-estimation/tests/test_eskf.py) compare dense
covariances with an ODE solver, check the reset by numerical differentiation,
and compare the angle and gyro-bias marginal with the attitude-only MEKF.

### Reproduce the accelerating turn

Run from the repository root. Each trial lasts four seconds. Separate random
streams control initial errors, IMU errors and external aiding.

```sh
python3.12 -m scripts.ci qualification
.venv-qualification/bin/python -m qualification.eskf_qualification \
  --method sola --seed 2028 --trials 1000
.venv-qualification/bin/python -m qualification.eskf_qualification \
  --method van_loan --seed 2028 --trials 1000
```

The [study](eskf_qualification.py) starts at rest and integrates constant
world acceleration and body rate. At 25 Hz, supply the IMU simulator with
world velocity minus gravity times elapsed time. It differences velocity in
the starting body axes. Prediction adds world gravity once. A separate
[noise-free check](tests/test_eskf_qualification.py) uses unequal sample
intervals and changing rotation axes.

Independent position (1 Hz, 0.2 m per axis) and velocity (5 Hz, 0.05 m/s)
observations refer to the IMU origin. At coincident times fuse position first.
Each trial contributes the last pre-fit NIS of each sensor and one terminal
NEES after both updates. Bias truth includes turn-on offset and accumulated
walk. The reported RMSEs use three-dimensional error norms.

| Method | NEES | Position NIS | Velocity NIS | Position RMSE |
| --- | ---: | ---: | ---: | ---: |
| Solà | 15.143 | 2.989 | 3.133 | 0.1624 m |
| Van Loan | 15.195 | 2.988 | 3.133 | 0.1624 m |

For 1,000 trials the individual 95% reference intervals are 14.662–15.341
for NEES and 2.850–3.154 for NIS. An initial 100-trial run with seed 2027
gave low NEES for both methods (13.624 and 13.729 against 13.946–16.092).
The paired methods share sensor samples. The larger run uses a different
seed. Routine CI runs a 50-trial regression per method with seed 2027.
These results concern a short synthetic maneuver with synchronized aiding.
They do not establish long-duration drift, full observability or hardware
performance.

### Acceleration knowledge and loss of navigation aiding

The default predictor computes acceleration from each new IMU sample. Its
constant-acceleration approximation lasts one sample. The original
`constant` study also uses constant truth acceleration over the whole run.
Use `--motion ramp` to separate those assumptions. The ramp changes world
acceleration linearly from (0.8, −0.3, 0.2) m/s² to its negative over two
seconds and back over the next two seconds. Body angular rate remains fixed.

A model can supply an [independent acceleration prior](../packages/quatops-estimation/docs/process-models.md#use-an-independent-acceleration-model)
each step. In this simulation `--prior-std 0.1` adds fresh, isotropic Gaussian
error of 0.1 m/s² per axis to the starting world acceleration and supplies
the exact commanded jerk. This represents an idealized second information
source. The IMU, initial state and external aiding draws stay paired across
runs. During the outage the simulation still draws position and velocity
measurements but withholds both from the filter.

```sh
.venv-qualification/bin/python -m qualification.eskf_qualification \
  --motion ramp --seconds 60 --outage-seconds 30 \
  --seed 2029 --trials 50
.venv-qualification/bin/python -m qualification.eskf_qualification \
  --motion ramp --seconds 60 --outage-seconds 30 --seed 2029 \
  --trials 50 --prior-std 0.1
```

The outage is centered to the nearest IMU tick, rounding down at a tie.
The start checkpoint includes any scheduled aiding at that time. The end
checkpoint precedes reacquisition. Position RMS uncertainty is the square
root of the ensemble mean trace of the position covariance.

| Solà prediction | Position RMSE at 15 s | At 45 s | Predicted RMS at 45 s | At 60 s |
| --- | ---: | ---: | ---: | ---: |
| IMU only during outage | 0.108 m | 38.94 m | 35.31 m | 0.122 m |
| IMU plus independent prior | 0.106 m | 3.13 m | 3.21 m | 0.122 m |

For a ten-minute endurance check, use `--seconds 600 --outage-seconds 300
--seed 2030 --trials 3` with both commands. At 450 seconds the position
RMSE was 18.18 km with IMU alone and 136.87 m with the prior. Both recovered
to about 0.14 m after 150 seconds of renewed aiding. Three trials exercise
numerical recovery only. Large unaided errors can exceed the local
linearization's useful range. These numbers do not predict field accuracy.

### How the prior enters the filter

Write `u` for the IMU-derived world acceleration and `m` for the model's
interval mean, start acceleration plus half the jerk times the interval.
For independent per-axis variances `R` (accelerometer) and `M` (model),
the innovation `m − u` has noise variance `M + R`. Its Jacobian is the
velocity dynamics row with respect to the local angle and accelerometer
bias. The optional gate tests the full innovation covariance, including
state uncertainty. On rejection, discard both the model and its jerk.

After correcting the state, recompute `u`. Use the mean
`w u + (1 − w) m` with `w = M / (M + R)`. The noise in this weighted
average is uncorrelated with the difference used in the correction. Scale
the velocity dynamics row by `w` and use effective acceleration variance
`R M / (R + M)`. For known linear change, subtract `jerk × dt³ / 12`
from the constant-mean position increment. The two covariance integrators
retain their respective short-step and frozen-model approximations.

The [filter tests](../packages/quatops-estimation/tests/test_eskf.py) compare
the conditioned velocity and bias against a joint Gaussian solution and
check recovery with large position cross-covariances. At rest, translation
aiding and known zero acceleration still leave heading and vertical gyro
bias unobservable. An independent attitude update reduces both uncertainties.

### Continuous translation process noise

The [process noise API](../packages/quatops-estimation/docs/process-models.md#choose-a-translation-process-noise-model)
uses the final letter for the quantity driven by white noise. Its discrete
covariance is additive to the inertial and bias process covariance. The
default simulations above leave this option off.

For elapsed time $h$ and a world-axis spectral density matrix $S$, the
independent increment is $Q(h)=K(h)\otimes S$. In position-first order,

$$
K_{\mathrm{CWCV}}=[h],\qquad
K_{\mathrm{CWCA}}=
\begin{bmatrix}h^3/3 & h^2/2 \\ h^2/2 & h\end{bmatrix},
$$

$$
K_{\mathrm{CWCJ}}=
\begin{bmatrix}
h^5/20 & h^4/8 & h^3/6 \\
h^4/8 & h^3/3 & h^2/2 \\
h^3/6 & h^2/2 & h
\end{bmatrix}.
$$

These kernels integrate the outer product of the impulse response from
zero to $h$. For jerk that response is $(t^2/2,t,1)$, corresponding to
position, velocity and residual world acceleration. The residual occupies
indices 15–17 in the augmented ESKF. It is independent of gravity and
distinct from the sensor bias at indices 9–11. Supplying only the top-left
6×6 of the jerk covariance at every step would lose acceleration memory.

The [tests](../packages/quatops-estimation/tests/test_process_noise.py)
integrate the covariance ODE numerically for a non-diagonal spectral density.
They also compare a one-second prediction with successive 0.3 s and 0.7 s
predictions under each inertial integrator, isolating translation noise by
zeroing other dynamics and noise sources. This checks the cross-blocks and
time powers without assuming the full nonlinear filter is subdivision invariant.

### Vehicle-driven translation

The [vehicle API](../packages/quatops-estimation/docs/vehicles.md#vehicle-motion-models)
uses a discrete model at each prediction. Its six Jacobian rows replace
the position and velocity rows of the transition. The filter appends
gyro-driven local rotation dynamics and identity bias and residual dynamics.
It propagates the entire covariance, including the translation–attitude
cross-covariance. A model can also contribute independent control noise.

- The point-mass model uses the [NASA Glenn drag equation](https://www1.grc.nasa.gov/beginners-guide-to-aeronautics/drag-equation/).
  The acceleration factor is density times drag coefficient times reference
  area divided by twice the mass. For air-relative velocity $u$, step $h$
  and factor $k$, define $x=k h \lVert u\rVert$. Under drag alone, the
  next relative velocity is $u/(1+x)$ and relative displacement is
  $h u \log(1+x)/x$, using the continuous limit at zero. Constant wind
  adds its world displacement. Other forces use symmetric half steps.
- The rear-axle model uses the [MathWorks bicycle kinematics convention](https://www.mathworks.com/help/releases/r2023a/pdf_doc/robotics/robotics_ug.pdf#page=652).
  The turn angle is signed distance times steering tangent divided by
  wheelbase. A midpoint-heading chord handles forward and reverse turns
  continuously through zero curvature. The two control derivatives map
  independent speed and steering uncertainty into a joint 6×6 covariance.

The [model tests](../packages/quatops-estimation/tests/test_motion.py)
compare drag with independent ODE integration and the bicycle with analytic
quarter circles and straight travel. Central differences perturb all 18
local coordinates, including orientation and residual acceleration, then
compare the propagated dense covariance. Separate control perturbations
check speed and steering noise near zero and in a turn. These tests validate
the equations under their assumptions. They do not establish vehicle-specific
parameters or accuracy on road or flight data.
