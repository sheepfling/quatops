# QuatOps Estimation

Use `mekf` for attitude and gyro bias, or [`eskf`](#inertial-navigation)
for position, velocity, attitude and both IMU biases. Both use body-to-world
Hamilton **wxyz** and local angle errors. Requires Python 3.12+. Install both
local distributions from the repository root in a virtual environment.

```sh
python -m pip install ./packages/quatops ./packages/quatops-estimation
```

## Choose an entry point

| I need to | Start with |
|---|---|
| Estimate attitude and gyro bias | [`mekf`](#attitude-and-gyro-bias) |
| Integrate an accelerometer and gyro with known gravity | [`eskf`](#inertial-navigation) |
| Fuse GPS or an independent attitude fix | [`filtering.update`](#gps-and-star-tracker-updates) |
| Supply my own state, dynamics, noise or sensor | [`inference`](#custom-state-spaces-and-davis-partitions) |
| Combine gravity, thrust and air loads | [Force composition](#compose-forces) |
| Compare filter accuracy and cost | [Paired Monte Carlo trials](#compare-filter-rules) |
| Configure a complete navigation bank from JSON | [Load a navigation configuration](#load-a-navigation-configuration) |
| Handle missing gyro samples or fuse measured angle increments | [Angular prediction](#estimate-body-rates-through-gyro-outages) |
| Run paired qualification and generate diagnostics | [Flight studies](../../qualification/README.md#flight-qualification-checklist) |
| Prescribe mode transitions | [Named switching policies](#prescribe-mode-transitions) |
| Switch between models | [Generic IMM](#mix-models-in-a-common-space) or [navigation IMM](#switch-between-csac-and-cvac-with-an-imm) |
| Select EKF, CKF, UKF or square-root storage | [Filter selection](#choose-the-filter-and-covariance-form) |
| Get physical position, velocity and acceleration | [PVA projection](#project-a-model-to-position-velocity-and-acceleration) |

Every prediction and correction returns a new estimate or the unchanged
prior. Assign the result. For a diagnostic update continue with
`result.state`. Keep a model bank intact between calls. Examples within
each walkthrough run in order.

## Attitude and gyro bias

```python
import numpy as np
from quatops_estimation import mekf

state = mekf.State(
    attitude=(1.0, 0.0, 0.0, 0.0),
    bias=(0.0, 0.0, 0.0),
    covariance=np.diag([0.2**2] * 3 + [0.05**2] * 3),
)
state = mekf.predict(state, (0.01, 0.0, 0.0), dt=0.01,
                     gyro_std=0.002, bias_walk_std=0.0001)
state = mekf.observe_vector(state, world=(0, 0, 1), body=(0, 0, 1), std=0.01)
```

Covariance coordinates are local angle error (rad) then bias error (rad/s).
Supply body rates in rad/s, elapsed seconds, per-sample gyro noise in rad/s
and bias walk in (rad/s)/√s. A single vector leaves rotation about it
unobserved. Use a second nonparallel vector or `observe_attitude` for heading.

| Prediction method | Installation |
|---|---|
| `sola` (default short step), `closed_form` | Base |
| `van_loan` | `./packages/quatops-estimation[van-loan]` |
| `numba` (compiled closed form) | `./packages/quatops-estimation[performance]` |

The separate `algorithm=` argument selects `"ekf"` (default), `"ckf"` or
`"ukf"` on prediction, vector and direct attitude updates. For a factored
attitude filter, start with `mekf.RootState.from_state(state)` and keep
passing the returned estimate to those same functions. A direct attitude
observation uses the local rotation residual. The prediction method above
sets the discretization of additive process noise for sigma-point methods.

For the equations, simulation setup and consistency checks see
`qualification/README.md` in the checkout. The simulator is a test dependency.

## Reject a suspect measurement

**Initialize before gating.** A tight attitude covariance around a poor
initial guess can cause every valid tracker reading to be rejected.
When a trusted independent startup attitude is available, initialize from
it and its body-local angular covariance. Use the next independent reading
for correction. Monitor consecutive rejections and position drift as well
as attitude error. See the [startup and outage replays](../../qualification/README.md#nonlinear-stress-replay).

Individual filter observations accept an optional `max_nis`. Compare the returned
state by identity to tell whether the filter rejected the sample.

```python
updated = mekf.observe_vector(
    state, world=(1, 0, 0), body=(0, 1, 0), std=0.01, max_nis=12.0
)
if updated is state:
    print("Field measurement rejected")
state = updated
```

The filter compares the pre-fit normalized innovation squared (NIS) with the
threshold before applying any correction. A rejected measurement leaves the
attitude, bias and covariance untouched. Equality passes. Omit the threshold
to accept every valid observation and skip the score calculation.

The example threshold is illustrative. Choose it for the sensor model and
false rejection rate. With independent Gaussian component noise and an
accurate local linearization, the nominal reference is chi-square with three
degrees of freedom. Vector observations retain magnitude, so a radial error
also contributes. Unit-normalized sensor data may need a different noise model.

## Custom state spaces and Davis partitions

Use `quatops_estimation.inference` when you own the dynamics or state
layout. The navigation examples below are optional. A point can be a
quaternion, vector or domain record. Its error dimension comes from
`space.minus(point, point)`. Keep points stable while in use. Estimates
snapshot the lower covariance factor and retain the point by reference.

For example, a motor has a speed and an additive sensor drift. Only speed
enters the nonlinear drag term. Both inputs affect the speed reading.
The disturbance law can change independently of the dynamics.

```python
import numpy as np
from dataclasses import dataclass
from quatops_estimation.inference import (
    Estimate, EuclideanSpace, NoiseFactor, Observation, Partition,
    ProcessModel, predict, update,
)

class Motor(ProcessModel[np.ndarray, float]):
    def propagate(self, point: np.ndarray, control: float, dt: float) -> np.ndarray:
        speed, drift = point
        return np.array([speed + dt * (control - 0.01 * speed * abs(speed)), drift])

    def partition(self, point: np.ndarray) -> Partition:
        return Partition(nonlinear=(0,), linear=(1,))

    def linear_response(
        self, point: np.ndarray, control: float, dt: float,
        reference: np.ndarray, directions: np.ndarray,
    ) -> np.ndarray:
        # Conditional drift increments pass through unchanged.
        return directions

def disturbances(point: np.ndarray, control: float, dt: float) -> NoiseFactor:
    return NoiseFactor(columns=np.sqrt(dt) * np.diag([0.1 + 0.01 * abs(control), 0.02]))

@dataclass(frozen=True, kw_only=True)
class SpeedReading(Observation[np.ndarray]):
    measured: float

    def residual(self, point: np.ndarray) -> np.ndarray:
        return np.array([self.measured - point.sum()])

    def noise(self, point: np.ndarray) -> np.ndarray:
        return np.array([[0.04]])

    def jacobian(self, point: np.ndarray) -> np.ndarray:
        return np.array([[1.0, 1.0]])

motor = Estimate(
    space=EuclideanSpace(), point=np.array([5.0, 0.0]), factor=np.diag([0.3, 0.1]),
)
predicted_motor = predict(
    motor, model=Motor(), control=0.5, dt=0.1, noise=disturbances, algorithm="hybrid",
)
corrected_motor = update(predicted_motor, SpeedReading(measured=5.1)).state
```

- **Geometry.** Use `AttitudeSpace()` for a Hamilton wxyz quaternion with
  three body-local errors. For a composite state implement `StateSpace[T]`
  with injection (`plus`), difference (`minus`) and the tangent transport
  matrix after injection (`reset`). The default mean iterates in that chart.
  [The rotor test](tests/test_inference.py) places attitude between speed
  and drift. `filtering.NavigationSpace()` supports existing `eskf.Nominal`
  layouts. Use `filtering.as_estimate(nav)` to bring an existing full or
  square-root navigation state into generic inference. Choose the common
  state explicitly for a generic IMM.
- **Noise.** The optional process law receives the prior, control and interval
  once per prediction. Return a discrete covariance in output error order,
  rectangular `NoiseFactor` columns or `ContinuousNoise` with frozen F, G and
  spectral density for Van Loan integration (install the `van-loan` extra).
  Each is additive and independent of the prior error. An observation supplies
  positive definite noise or a lower Cholesky factor at the prior. Correlated
  channels belong in a joint observation.
- **Algorithms.** Choose `ekf`, `ckf`, `ukf` or `hybrid` independently on
  prediction, projection and update. EKF defaults to centered differences.
  Euclidean and navigation spaces scale each additive step by the larger
  of one and the absolute coordinate value. Angular differences stay local.
  Custom spaces can override `difference_steps(point)` to supply one finite,
  positive perturbation per local axis. Prefer analytic Jacobians when the
  function varies sharply over the default steps. Measurement
  Jacobians differentiate the prediction, while residuals subtract it.
  Use `project` to map a point and its uncertainty into another space.
- **Davis partitions.** Declare ordered local error indices per operation.
  For k nonlinear axes the rule samples 2k lifted points (one central
  point when k is zero). At each point the map must be affine in the linear
  directions in the chosen charts. Omitted directions must leave the output
  unchanged. A state carried forward unchanged is a **linear input**.
  The QR lift keeps cross-correlations. The optional `linear_response`
  returns output increments for the supplied columns, expressed in the
  output mean chart. Without it the rule evaluates one additional affine
  increment per linear column per point. Prefer full CKF when unsure.
  Check the partition against independent moments and representative data.

## Verify a custom model

Start with one representative prior, control interval and measurement. These
checks ship with the estimator and run only when called. Continue the motor
example above in a test or an interactive session.

```python
from quatops_estimation.verification import verify_observation, verify_process

report = verify_process(
    motor, model=Motor(), control=0.5, dt=0.1, noise=disturbances, algorithm="hybrid",
)
report.assert_valid()
verify_observation(predicted_motor, SpeedReading(measured=5.1)).assert_valid()
```

- Run `verify_space(prior)` on its own to isolate injection, difference and
  reset transport. Both model checks include it. Use deterministic callbacks
  since checks evaluate them repeatedly. Invalid covariance inputs, dimensions
  and chart excursions raise directly.
- Supplied Jacobians are compared with centered differences even when the
  selected algorithm skips them. Observation derivatives describe the
  prediction. Use residuals in fixed coordinates across samples. For a
  prior-local attitude sensor, center the reading at the prior for this test.
- Declared Davis partitions are probed for omitted dependencies, conditional
  affinity and any supplied linear response. Include correlated priors and
  repeat at several operating points. Adjust `Settings(radius=...)` to keep
  local probes inside the chart.
- Inspect `report.checks` for the worst component index and error ratio per
  comparison. Ratios above one fail. Defaults allow an absolute error of
  1e-7 plus 1e-5 times the expected magnitude. Sampling checks add five
  estimated standard errors per component over 2,048 Gaussian prior draws
  with seed zero. Pass `settings=Settings(samples=8192, seed=42)` from
  `quatops_estimation.verification` to repeat with a larger sample.

Sampling compares the selected rule's predictive mean and covariance against
direct propagation or residual evaluation, subtracting independent additive
noise from the filter covariance. A failure can reveal approximation error
even with correct derivatives. Compare rules and prior scales before changing
tolerances. These local checks cannot establish physical accuracy, noise
calibration or long-run consistency. Use independent truth and the
[replay studies](../../qualification/README.md) for those questions.

## Replay a custom model against truth

Use `verification.replay` when you have a sequence of controls, independent
truth and sensor readings. For the motor above, a control of 0.25 balances
drag at speed 5. Here the sensor has a fixed drift of 0.04. Truth is used
only for scoring.

```python
from quatops_estimation.verification import Epoch, replay

rng = np.random.default_rng(41)
epochs = (
    Epoch(
        dt=0.1, control=0.25, truth=np.array([5.0, 0.04]),
        measurements=(SpeedReading(measured=5.04 + rng.normal(scale=0.2)),),
    )
    for _ in range(100)
)
trace = replay(motor, epochs, model=Motor(), algorithm="hybrid", update_algorithm="ekf")
last = trace.steps[-1]
print(last.nees, last.innovations[0].nis, last.covariance_condition)
print(trace.observable_rank, trace.singular_values, trace.settled_at([0.1, 0.1]))
```

- Supply a nonempty iterable. Each epoch predicts for `dt` seconds with the
  given control, applies readings in order and then compares against end
  truth. Omit measurements during outages. Pass `noise=` for process noise
  and `max_nis=` for a common gate. The final estimate is `trace.final`.
- `step.error` is truth relative to the posterior in local error order.
  `settled_at` returns the earliest epoch from which all errors stay within
  per-axis absolute bounds through the final sample, or `None` if outside
  at the end. Check the duration of that interval before declaring convergence.
- Normalized estimation error squared (NEES) has nominal expectation equal
  to the local dimension under a calibrated Gaussian model. A numerically
  rank-deficient factor gives `nees=None` and infinite covariance condition.
  Each innovation retains its pre-gate NIS, dimension and acceptance. Compare
  the same epoch across independent trials for calibration. Successive
  posterior errors within one run are correlated.
- Local observability uses the stacked accepted sensor Jacobians multiplied
  by cumulative state transitions along a separate open-loop trajectory.
  Callbacks must be deterministic. The unweighted singular values depend on
  units and linearization. Use `rank_rtol` to investigate weak directions or
  finite-difference noise. Full rank alone cannot establish global observability
  or good conditioning.

## Compare filter rules

Install the optional SciPy dependency with
`python -m pip install './packages/quatops-estimation[ensemble]'` after
installing the core package. The [attitude example](../../qualification/attitude_ensemble.py)
shows a complete simulation. To adapt the motor example above, supply a
function that draws a fresh prior and a repeatable sequence of epochs.

```text
from quatops_estimation.ensemble import Trial, compare

def generate(rng):
    drift = rng.normal(scale=0.1)
    return Trial(prior=motor, epochs=[
        Epoch(dt=0.1, control=0.25, truth=np.array([5.0, drift]),
              measurements=(SpeedReading(measured=5 + drift + rng.normal(scale=0.2)),))
        for _ in range(100)
    ])

rows = compare(generate, model=Motor(), trials=64, seed=41,
               limits=[0.5, 0.3], update_algorithm="ekf")
for row in rows:
    print(row.algorithm, row.nees, row.nis, row.divergence_rate, row.median_filter_seconds)
```

Use the supplied random generator for every draw. Each method receives the
same trial. By default EKF, CKF, UKF and Davis hybrid use matching prediction
and update rules. Specify a common update rule to isolate prediction as
above. Omit hybrid with `algorithms=("ekf", "ckf", "ukf")` if partitions are
unavailable. Keep state units, terminal time, sensor order and dimensions
fixed across trials.

- Terminal mean NEES and each terminal sensor's pre-gate mean NIS include
  nominal 95% chi-square reference ranges. These are individual checks.
  NEES is unavailable if any terminal covariance loses rank. No terminal
  readings gives an empty NIS tuple.
- Any posterior axis crossing its absolute limit counts once per trial.
  The report includes an exact 95% binomial confidence interval. Reproduce
  an ID from `diverged_trials` with the same seed, `first_trial=id` and
  `trials=1`. Exceptions stop comparison and carry the failing seed and ID.
- Timing is median wall time per history for prediction and update calls.
  Simulation, observability and scoring are excluded. Compare on the same
  machine under similar load.

## Mix models in a common space

Use `quatops_estimation.mixture.Bank` for any common point type. For
example, the motor above can switch between two disturbance levels.
`shared_mode` supplies the identity maps when all hypotheses use the same
coordinates and observations.

```python
from quatops_estimation import mixture

quiet = mixture.shared_mode(
    name="quiet", probability=0.8, state=motor, model=Motor(),
    algorithm="hybrid", noise=disturbances,
)
rough = mixture.shared_mode(
    name="rough", probability=0.2, state=motor, model=Motor(),
    algorithm="ckf", noise=lambda x, u, dt: np.diag([1.0, 0.04]) * dt,
)
motors = mixture.Bank(modes=(quiet, rough))
motors = motors.predict(
    transition=[[0.95, 0.05], [0.1, 0.9]], control=0.5, dt=0.1,
)
events = []
motors = motors.update(SpeedReading(measured=5.1), on_mode=events.append)
for event in events:
    print(event.state.name, event.nis, event.accepted)
fused = motors.estimate()
probabilities = {mode.name: mode.probability for mode in motors.modes}
```

Both `mixture.Bank.update` and `imm.Bank.update` accept an optional
`on_mode` callback. It receives the actual `Update` once per active mode,
in bank order, including rejected observations. The event contains the
innovation, its covariance, NIS, log likelihood and local state. Read
the prior weight from `event.state.probability` and the new weight from
the returned bank. Use a fresh list per observation or consume events
directly to avoid retaining state history. Callback exceptions propagate.

Continue with the returned bank. The fused estimate is a summary. Each
hypothesis retains its own posterior. Transition rows are sources, columns
are destinations, and each row sums to one for the chosen time interval.

For different layouts, use `mixture.Mode` and supply three functions.

| Function | Contract |
|---|---|
| `export(local)` | Project a local estimate into the common space with its covariance. |
| `enter(common)` | Construct a destination estimate, including a prior for missing dimensions and any known correlations. |
| `sensor(data)` | Interpret the same reading as an `Observation` of the local point. |

On a switch the destination receives `enter(source.common())`. Staying in
the same mode preserves the full local state. The bank mixes in destination
coordinates before prediction. To fuse outputs it mixes common estimates
using the space's mean and inverse reset transport, including between-mode
spread. Keep all points in one unambiguous chart with nonsingular reset
matrices. Use a consistent common space class, dimension, axes and units.
The bank checks type and size when combining estimates. Coordinate meanings
and the validity of each mapping remain the model author's responsibility.

All active modes must score the same measurement in the same coordinates
and units. A gate gives rejected modes zero probability. If all reject, the
original bank is returned. A later transition can revive inactive modes.
See the [scalar heading and quaternion switch](tests/test_mixture.py)
for a local heading chart and the [navigation IMM](#switch-between-csac-and-cvac-with-an-imm)
for the specialized 15-coordinate `imm.Bank` convenience API.

## Compose forces

Choose the motion law for the mean first. In a planet-centered inertial
frame use central gravity for two-body coast. Add J₂ for an axisymmetric
perturbation about z. For measured IMU specific force in a local constant
gravity frame, use [inertial navigation](#inertial-navigation) below.

```python
from math import sqrt

import numpy as np
from quatops_estimation import eskf, filtering
from quatops_estimation.forces import CentralGravity, TranslationalDynamics

mu = 3.986004418e14  # m³/s²
radius = 6_378_137.0  # m
r = 7_000_000.0
satellite = eskf.State(
    position=(r, 0.0, 0.0), velocity=(0.0, sqrt(mu / r), 0.0),
    attitude=(1.0, 0.0, 0.0, 0.0),
    accel_bias=(0.0, 0.0, 0.0), gyro_bias=(0.0, 0.0, 0.0),
    covariance=np.diag([100.0] * 3 + [0.01] * 3 + [1e-8] * 9),
)
gravity = CentralGravity(mu=mu, radius=radius)
orbit = TranslationalDynamics(forces=[gravity], substeps=4)
coasted = filtering.predict(
    satellite, model=orbit, dt=60.0, gyro=(0, 0, 0),
    gyro_std=0.0, gyro_walk_std=0.0, accel_walk_std=0.0,
)
```

The default `j2=0` gives the central field. A supplied radius guards against
interior evaluations, including intermediate stages and sigma points.
For powered flight the following example adds a short body-axis burn and
a single exponential atmosphere to a near-surface state. Use consistent
SI units throughout. These inputs are illustrative.

```python
from dataclasses import replace
from quatops_estimation.aerodynamics import Aerodynamics, ExponentialAtmosphere
from quatops_estimation.forces import BodyThrust

vehicle = replace(satellite, position=(radius + 8000., 0., 0.), velocity=(40., 500., 0.))
air = Aerodynamics.csac(coefficient=0.002, density=1.2)
atmosphere = ExponentialAtmosphere(
    air=air, radius=radius, scale_height=8000., angular_velocity=(0., 0., 7.292115e-5),
)
burn = BodyThrust(thrust=(1500., 0., 0.), mass=100., mass_flow=0.3)
powered = TranslationalDynamics(
    forces=[replace(gravity, j2=1.082629821313e-3), atmosphere, burn],
)
advanced = filtering.predict(
    vehicle, model=powered, dt=0.1, gyro=(0, 0, 0), algorithm="hybrid",
    gyro_std=0.0, gyro_walk_std=0.0, accel_walk_std=0.0,
)
```

- `BodyThrust` uses body newtons, interval-start kg and kg/s consumed.
  Update the prescribed mass before each subsequent interval and before
  projecting endpoint acceleration, or initialize the estimates below.
  Navigation prediction rotates thrust at each RK4 stage using the same
  bias-corrected held gyro sample as attitude propagation. Position,
  velocity and attitude share its noise, including cross-covariances.
  Split at cutoff and changes of rate or thrust. For standalone calls use
  `powered.with_gyro(raw_rate)(vehicle, dt)`. An unbound standalone call
  holds attitude fixed. Substeps refine the integration within a sample.
- Supply an existing `Aerodynamics` directly for prescribed density and
  wind. Its configured external acceleration remains active. Avoid counting
  gravity twice. For local flat-world experiments use `UniformGravity`.
  The exponential model uses the air density at its reference sphere,
  adds atmospheric rotation to wind and propagates both position gradients.
  The prescribed aero coefficients include inverse mass. Update them separately
  if they vary. Named coefficients default to constant during prediction.
  See [scalar dynamics](#choose-a-scalar-parameter-model) for soft bounds.
- Choose [process noise](#choose-a-translation-process-noise-model) separately.
  A residual acceleration state adds to the force sum once. Existing
  free-chain noise is an additive discrete approximation under nonlinear
  forces. The RK4 state transition propagates prior covariance through the
  coupled dynamics. Uncertainty in prescribed inputs is excluded.
- For a custom term implement `forces.Force.evaluate(state, elapsed)`.
  Return `ForceEvaluation` with world acceleration and its 3 × state.dimension
  Jacobian in [local error order](#inertial-navigation). Exclude the shared
  residual. Override `dependencies` only when you can bound every state axis
  that can influence the term throughout a step. Hybrid samples all axes by
  default. See the [spring example and derivative checks](tests/test_forces.py)
  and [three-orbit outage study](../../qualification/README.md#orbital-coast).

### Estimate thrust and mass

Use `BodyThrust.initialize` for a constant body thrust vector with uncertain
components and uncertain starting mass. Continue the powered example.

```python
from quatops_estimation.aerodynamics import LayeredAtmosphere

layers = LayeredAtmosphere.standard(
    air=air, radius=radius, angular_velocity=(0., 0., 7.292115e-5),
)
turning = TranslationalDynamics(forces=[gravity, layers, burn], substeps=4)
estimate = burn.initialize(vehicle, prior=np.diag([25.**2] * 3 + [2.**2]))
estimate = filtering.predict(
    estimate, model=turning, dt=0.1, gyro=(0., 0., 0.25),
    gyro_std=0.001, gyro_walk_std=0., accel_walk_std=0.,
)
assert np.isclose(estimate.parameters["mass_kg"], 99.97)
```

- Initialize once on a state without named parameters. The joint prior
  follows `thrust_x`, `thrust_y`, `thrust_z` (N) and `mass_kg` (kg).
  Prediction consumes mass at the supplied kg/s. Aiding corrects all four
  coordinates through their correlations. The state values take precedence
  over the configured starting values. Ensure all samples retain positive
  mass. The additive Gaussian state has no positivity constraint.
- Velocity measurements mainly constrain the thrust-to-mass ratio.
  Use independent mass or thrust information to separate them. The model
  assumes a known flow rate. Drop burn parameters on shutdown using
  `without_parameters()` when no longer needed.
- `LayeredAtmosphere.standard` uses selected geometric-altitude densities
  from [U.S. Standard Atmosphere 1976, Table 1](https://www.pdas.com/bigtables.html)
  with log-linear interpolation from 0 to 500 km. To supply a local profile,
  pass increasing `DensityLevel(altitude=..., density=...)` records in m
  and kg/m³ to `LayeredAtmosphere(..., levels=...)`. Its absolute densities
  replace `air.density`. Include margin for sigma points and stage states.
  Out-of-range heights raise `ValueError`. At a knot the gradient follows
  the higher layer except at the upper endpoint.
- See the [scheduled IMM mission](../../qualification/README.md#synthetic-friendship-7-replay)
  for model entry, noisy corrections and a complete simulated descent.

## Inertial navigation

Use the 15-error-state filter with a known constant gravity vector in a
local Cartesian world frame. A level, stationary IMU in a z-up world reads
positive z specific force. The following example starts at rest.

```python
import numpy as np
from quatops_estimation import eskf

# Initial per-axis uncertainty in m, m/s, rad, m/s² and rad/s.
sigma = np.repeat([1.0, 0.2, 0.05, 0.1, 0.01], 3)
nav = eskf.State(
    position=(0.0, 0.0, 0.0),
    velocity=(0.0, 0.0, 0.0),
    attitude=(1.0, 0.0, 0.0, 0.0),
    accel_bias=(0.0, 0.0, 0.0),
    gyro_bias=(0.0, 0.0, 0.0),
    covariance=np.diag(sigma**2),
)
nav = eskf.predict(
    nav, dt=0.01, gravity=(0.0, 0.0, -9.81),
    accel=(0.0, 0.0, 9.81), gyro=(0.0, 0.0, 0.0),
    accel_std=0.15, gyro_std=0.01,
    accel_walk_std=0.001, gyro_walk_std=0.0002,
)
nav = eskf.observe_velocity(nav, (0.0, 0.0, 0.0), std=0.05)
nav = eskf.observe_position(nav, (0.1, 0.0, 0.0), std=0.2)
```

Supply **body specific force including the support force**, before subtracting
bias or compensating gravity. Supply body angular rate in rad/s. Each noise
standard deviation is per sample. For white noise density in units per √Hz,
use the simulator convention of density divided by √dt. Bias walk strengths
are in bias units per √s. These shortcuts use positive isotropic per-axis
standard deviations. Choose these numbers from the sensor model.

Position and velocity observations refer to the IMU origin in world axes.
Use `eskf.observe_attitude` for independent orientation measurements.
Apply observations at their timestamp, splitting prediction intervals as
needed. Sequential updates assume independent measurement errors. Do not
reuse the propagation sample as independent aiding.

The default `sola` covariance step needs NumPy. Use `method="van_loan"`
with the `van-loan` extra for frozen continuous dynamics. Both use the same
start-of-interval nominal integration. Gravity estimation, Earth rotation
and delayed measurements are outside this model.

### GPS and star-tracker updates

Start with `nav` from [inertial navigation](#inertial-navigation).

Predict to the observation time first. Each call returns a new estimate in
the same form as its input (full or square root). Continue with `result.state`
even on rejection, when it is the original estimate. Here two independent
sensors report at the same instant.

```python
from quatops_estimation.filtering import update
from quatops_estimation.measurements import GpsPosition, StarTracker

fix = GpsPosition(
    position=(0.55, 0.02, 0.1),
    lever_arm=(0.5, 0.0, 0.0),
    covariance=np.array([[0.04, 0.01, 0], [0.01, 0.04, 0], [0, 0, 0.25]]),
)
stars = StarTracker(
    attitude=(1.0, 0.0, 0.0, 0.001),
    covariance=np.diag(np.deg2rad([0.01, 0.01, 0.05])**2),
)
gps_result = update(nav, fix, algorithm="ckf", max_nis=11.345)
result = update(gps_result.state, stars, max_nis=11.345)
aided = result.state
print(result.accepted, result.innovation, result.nis)
```

- Convert GPS coordinates and covariance into the navigation world frame
  (meters and m²). The optional lever arm runs from the IMU to the antenna
  in body axes. It defaults to zero. `WorldVelocity` expects the velocity
  of the IMU origin, so correct any antenna rotational velocity upstream.
- Apply tracker mounting and reference-frame conversions before fusion.
  Supply body-to-world Hamilton wxyz. The innovation is a local body
  rotation vector in radians. Supply a 3×3 body angular covariance in rad².
  Keep attitude uncertainty local and initialize separately for large errors.
- The example uses a 99% chi-square gate for three Gaussian components.
  Choose the threshold for the measurement dimension. Omit it to disable
  gating. Inspect `innovation_covariance` and Gaussian `log_likelihood`
  even when rejected. Cross-covariances can update biases and model parameters.
- For an IMM use `bank = bank.update(fix, algorithm="ckf")` or
  `bank = bank.update(stars)`. A gate removes rejected modes from this
  update by assigning zero weight. If every active mode rejects, the bank
  stays unchanged. Choose the measurement algorithm independently of prediction.

For another sensor, subclass `measurements.MeasurementModel`. Provide an
m-vector `residual(point)` (measured minus predicted) and a positive definite
m×m covariance. Use one joint model for correlated measurements. The EKF
defaults to centered differences. An optional `jacobian(point)` returns the
derivative of the **prediction** in local error order. CKF and UKF sample
the residual in common coordinates. Set `linear` true only for an affine
map in the prior chart, as used for the direct attitude observation.

### Use an independent acceleration model

By default each call computes world acceleration from the current body
specific force, attitude, accelerometer bias and gravity. The predicted
translation holds that acceleration for one interval. The 15-state filter
does not carry acceleration as a state. Selecting Van Loan changes covariance
integration only.

If a separate source can predict net world acceleration, pass an
`AccelerationPrior` for that interval. For example, a calibrated test rig
might command a linear ramp. Here acceleration starts at 0.8 m/s² along
world x and increases at 0.4 m/s³. The IMU reading represents the interval
mean expressed in the starting body axes.

```python
command = eskf.AccelerationPrior(
    acceleration=(0.8, 0.0, 0.0),
    jerk=(0.4, 0.0, 0.0),
    std=0.1,
    max_nis=12.0,
)
nav = eskf.predict(
    nav, dt=0.01, gravity=(0.0, 0.0, -9.81),
    accel=(0.802, 0.0, 9.81), gyro=(0.0, 0.0, 0.0),
    accel_std=0.15, gyro_std=0.01,
    accel_walk_std=0.001, gyro_walk_std=0.0002,
    prior=command,
)
```

- Supply net kinematic acceleration, including any gravity effects already
  present in the trajectory. A stationary platform has zero net acceleration.
- `std` describes independent per-axis model error in m/s². Smaller values
  give the model more weight. Zero means exact. At least one of the model
  and accelerometer standard deviations must be positive.
- Jerk defaults to zero and is treated as known. Update the start acceleration
  on each call. Split the interval at changes of jerk.
- `max_nis` is optional. If the acceleration discrepancy exceeds the gate,
  prediction uses only the IMU for that step, dropping the jerk as well.
  A discrepancy alone cannot identify which source failed.

Use this model only for errors independent of the state, IMU and previous
intervals. Commands with persistent tracking error, drag computed from the
filter's velocity and thrust rotated with its attitude violate that assumption.
They need their own dynamics and covariance treatment. Reusing a correlated
estimate as fresh information can make the filter overconfident.

### Choose a translation process-noise model

Use `process_noise=` for **uncertainty in unmodeled world-frame motion**.
Use `prior=` for independent information about mean acceleration.
The `method=` argument selects the inertial covariance integrator. All three
choices are independent. Omitting `process_noise` adds no extra noise.

The last letter names the continuous white **driving noise** in this API.
Each block below has three world axes. Supply a scalar spectral density
for isotropic noise or a symmetric positive semidefinite 3×3 spectral
density matrix for coupled axes.

| Driver | White input | Density units | Discrete Q order | Error size |
| --- | --- | --- | --- | --- |
| `CWCV` | Velocity | m²/s | position | 15 |
| `CWCA` | Acceleration | m²/s³ | position, velocity | 15 |
| `CWCJ` | Jerk | m²/s⁵ | position, velocity, residual acceleration | 18 |

Starting with the `nav` state above, choose a driver and reuse it across
steps. The numerical values here illustrate units and are not tuning advice.

```python
from quatops_estimation.process_noise import WhiteNoise

model = WhiteNoise(driver="CWCA", spectral_density=0.04)
Q = model(0.01)  # 6×6 discrete covariance for a 10 ms interval
nav = eskf.predict(
    nav, dt=0.01, gravity=(0.0, 0.0, -9.81),
    accel=(0.0, 0.0, 9.81), gyro=(0.0, 0.0, 0.0),
    accel_std=0.15, gyro_std=0.01,
    accel_walk_std=0.001, gyro_walk_std=0.0002,
    process_noise=model,
)
```

For CWCJ, initialize the additional state once before prediction.

```python
nav = nav.with_residual_acceleration(std=0.2)
model = WhiteNoise(driver="CWCJ", spectral_density=np.diag([0.01, 0.01, 0.03]))
```

Pass this `model` to subsequent predictions. The appended state is **residual
world acceleration** beyond the IMU-derived value, distinct from body-frame
accelerometer bias. Its initial mean defaults to zero. Its initial per-axis
standard deviation is in m/s². For correlated initial errors construct
`eskf.State` with `residual_acceleration` and the full 18×18 covariance.
Measurements can correct this acceleration through the cross-covariances.
Stopping jerk noise preserves the estimated acceleration and its uncertainty.

For a custom model, pass any callable accepting elapsed seconds and returning
a finite symmetric positive semidefinite 3×3, 6×6 or 9×9 NumPy array in the
table's order. The filter adds that discrete covariance once per step.
For example, independent white velocity disturbances limited to the horizontal
plane can be expressed as follows.

```python
def horizontal_drift(dt: float) -> np.ndarray:
    return np.diag([0.02, 0.02, 0.0]) * dt
```

The callable supplies Q only. It cannot replace the nominal dynamics or
transition matrix. The extra disturbance must be independent of the modeled
IMU noise and bias walks. In particular, leave it off if the accelerometer
noise already accounts for the same uncertainty.

### Choose the state separately from the noise

`chains.transition` returns the exact transition `phi` and discrete covariance
`noise` for a free chain. Each letter adds three world axes. The highest
derivative in the state stays constant in the nominal prediction.

| State | Continuous white input | Example discrete excitation |
| --- | --- | --- |
| P | velocity | position jump |
| PV | acceleration | acceleration held over one interval |
| PVA | jerk | acceleration jump before flow |
| PVAJ | snap | jerk jump before flow |

```python
from quatops_estimation.chains import transition

coast = transition("PV", 0.2)
diffusion = transition("PV", 0.2, spectral_density=0.04)
held = transition("PV", 0.2, held_acceleration=0.04)
kick = transition("PVAJ", 0.0, start_increment=0.01)
```

The first three calls have the same nominal flow. White acceleration uses
m²/s³, held acceleration uses m²/s⁴. Splitting a continuous step preserves
its covariance. Redrawing a held value on each substep changes the model.
Supply an increment covariance only when the event occurs. A zero-duration
event changes uncertainty even though time has not advanced.

For the ESKF use `model=motion.free_chain` in `eskf.predict_motion`.
A 15-error state coasts at constant velocity. An 18-error state carries
net world acceleration in `residual_acceleration`. Use `process_noise=`
with the matching `WhiteNoise` driver above or a callable returning the
desired discrete covariance. For example, use
`lambda dt: transition("PV", dt, held_acceleration=0.04).noise` for a fresh
acceleration draw per prediction. Reconcile the acceleration baseline
before switching to IMU propagation, where only the residual is stored.
P remains standalone because the ESKF always carries velocity.

### Switch translation models

Start with a navigation estimate and choose what to keep. This example
starts a new acceleration prior, then estimates jerk from velocity observations.

```python
from quatops_estimation import motion

base = nav.without_parameters(drop_acceleration=True)
accelerating = base.with_residual_acceleration(std=0.5, mean=(1.0, 0.0, 0.0))
maneuver = motion.ConstantJerk(snap_density=0.03)
tracked = maneuver.initialize(accelerating, prior=0.04 * np.eye(3))
tracked = eskf.predict_motion(
    tracked, model=maneuver, dt=0.2, gyro=(0.0, 0.0, 0.1),
    gyro_std=0.01, gyro_walk_std=0.0002, accel_walk_std=0.001,
)
tracked = eskf.observe_velocity(tracked, (0.3, 0.0, 0.0), std=0.05)
jerk_x = tracked.parameters["jerk_x"]

# Retain the updated acceleration for PVA, or drop it for PV.
pva = tracked.without_parameters()
pv = tracked.without_parameters(drop_acceleration=True)
```

The 21-error PVAJ state carries net acceleration and world jerk.
`prior` is jerk covariance in m²/s⁶. White snap density in m²/s⁷ drives the
entire chain, including position–jerk correlations. Supply it once.
To continue under PVA or PV, pass the corresponding state to
`eskf.predict_motion` with `model=motion.free_chain`.

Marginalization retains the shared means and their full covariance block.
Discarded parameters and their correlations cannot be recovered by
initializing a new independent prior. Keep the state intact when only
controls or noise strengths change. Before switching to IMU prediction,
remove model parameters and drop net acceleration unless you have explicitly
converted it into a residual relative to the IMU.

### Estimate body rates through gyro outages

Use the ordinary gyro-driven predictor when the IMU supplies the rotation
increment. To predict through gaps, initialize latent body rates and use the
gyro as a measurement exactly once. This example uses a rotating thrust load
so angular uncertainty also affects velocity and position.

```python
from quatops_estimation.angular import BodyRate, ConstantRate, RigidBody
from quatops_estimation.forces import BodyThrust, TranslationalDynamics
from quatops_estimation.imm import Bank, Mode

drift = ConstantRate(spectral_density=1e-5)
turn = RigidBody(inertia=(2., 3., 4.), torque=(0., 0., 2.), spectral_density=1e-5)
laws = {"drift": drift, "turn": turn}
load = TranslationalDynamics(forces=[BodyThrust(thrust=(3., 0., 0.), mass=2.)])

def enter_rates(state: eskf.State) -> eskf.State:
    return drift.initialize(state, rate=(0., 0., 0.), prior=0.01 * np.eye(3))

rates = Bank(modes=tuple(
    Mode(name=name, state=enter_rates(base), model=load, probability=0.5,
         enter=enter_rates, state_group="rates")
    for name in laws
))
rates = rates.predict_angular(
    rotation=lambda mode: laws[mode.name], transition=[[.99, .01], [.01, .99]],
    dt=.02, gyro_walk_std=.0002, accel_walk_std=.001,
)
# Omit this update when the sensor is unavailable.
rates = rates.update(BodyRate(gyro=(0., 0., .01), covariance=1e-4 * np.eye(3)))
```

For an interval gyro instead of a point sample, call
`law.predict_increment(state, model=load, dt=dt, delta_angle=delta_angle, gyro_noise=Q)`
on an initialized angular law. Supply the measured body rotation vector in
radians and a 6×6 joint sensor covariance ordered delta angle then gyro bias
increment. The filter conditions the endpoint and mean rate on shared
angular disturbances and correlated bias innovations. The result includes
`state`, `mean_rate` (rad/s) and `nis`. Consume each sample once. During a
gyro outage call `law.predict` with the bias walk strengths instead.
See the [matched flight comparison](../../qualification/README.md#compare-rotational-predictors).

When a sensor reports an integrated body angle, use one bank operation
for prediction and gyro evidence. For example, the following interval is
20 ms long. The first three standard deviations are in rad and the final
three describe the gyro bias change in rad/s.

```python
Q = np.diag(np.repeat([2e-4, 3e-5], 3) ** 2)
rates = rates.predict_increment(
    rotation=lambda mode: laws[mode.name],
    transition=[[.99, .01], [.01, .99]],
    dt=.02, delta_angle=(0., 0., .0002), gyro_noise=Q, accel_walk_std=.001,
)
```

For a missing interval call `predict_angular` without a gyro update.
For a point sample use the earlier `BodyRate` example. Never fuse the
same sample twice. Pass `on_mode` to `predict_increment` to inspect
each mode's innovation, NIS and log likelihood before weight normalization.
For one angular law, `law.increment_diagnostics` returns those diagnostics
with a `GyroUpdate` as its state. Prefer `law.predict_increment` when only
the posterior, mean rate and NIS are needed.

The two modes share `omega_x`, `omega_y`, `omega_z` in rad/s. For
`ConstantAngularAcceleration`, provide an additional `acceleration` vector
in rad/s² and a 6×6 rate then acceleration prior. Give that layout its own
state group and entry rule. Cross-group switches retain the 15-state
navigation marginal. Initialize any translation parameters before angular
ones. Reserve `omega_*` and `alpha_*` for the angular law.

This path supports full covariance EKF prediction with analytic translation
derivatives. Angular noise uses a local white acceleration or jerk chain.
The predictor holds the midpoint body rate through the translation step.
Split long intervals and changes in torque. For a custom law subclass
`AngularModel` and supply acceleration and its local Jacobian. See the
[rotating thrust and dropout tests](tests/test_angular.py).


### Vehicle motion models

Use `eskf.predict_motion` when a vehicle model owns the position and velocity
prediction. Keep `eskf.predict` when the accelerometer drives translation.
Both paths preserve the same state and observation APIs, so the choice can
change between intervals. Apply one prediction per interval.

For a car, supply signed rear-axle speed and front wheel steering angle.
The model assumes a horizontal road with world z up, body x forward and
positive steering to the left. Position refers to the rear axle center.
Use measurements transformed to that point.

```python
from quatops_estimation import motion

car = motion.KinematicBicycle(
    wheelbase=2.7, speed=8.0, steering=0.12,
    speed_std=0.15, steering_std=0.005,
)
next_nav = eskf.predict_motion(
    nav, model=car, dt=0.02, gyro=(0.0, 0.0, 0.36),
    gyro_std=0.01, gyro_walk_std=0.0002, accel_walk_std=0.001,
)
```

Use m/s and radians. The bicycle follows a circular arc starting from the
projected body heading. It derives velocity from wheel speed each step.
Independent control uncertainties enter the position and velocity covariance
together. Gyro measurements propagate attitude. Steering does not correct
the gyro or estimate tire slip. Large disagreement between wheel and gyro
turn rates calls for checking sensor alignment and the no-slip assumption.

For flight or ballistic motion with wind, supply a quadratic drag factor
in inverse meters, world wind in m/s and other world acceleration in m/s².

```python
flight = motion.QuadraticDrag(
    coefficient=0.007, wind=(3.0, -1.0, 0.0),
    external_acceleration=(0.0, 0.0, -9.81),
)
next_nav = eskf.predict_motion(
    nav, model=flight, dt=0.02, gyro=(0.0, 0.0, 0.1),
    gyro_std=0.01, gyro_walk_std=0.0002, accel_walk_std=0.001,
)
```

Drag acts on air-relative velocity. The model divides the non-drag impulse
equally before and after the exact drag step. Use shorter steps if gravity
or thrust changes velocity substantially. Lift, stall and rotational
aerodynamics require a different model.

#### Prescribe changing air conditions and directional loads

Use a fresh set of conditions per interval. This example chooses a
flow-relative load and a world z reference.

```python
from dataclasses import replace
from quatops_estimation.aerodynamics import Aerodynamics

air = Aerodynamics(
    representation="vtc", coefficient=(-0.002, 0.0012, 0.0008),
    density=1.2, wind=(3.0, 0.0, 0.0), reference_axis=(0.0, 0.0, 1.0),
    external_acceleration=(0.0, 0.0, -9.81),
)
load = air.load((36.0, 22.0, 0.0))
next_nav = eskf.predict_motion(
    nav, model=air, dt=0.02, gyro=(0.0, 0.0, 0.1),
    gyro_std=0.01, gyro_walk_std=0.0002, accel_walk_std=0.001,
)
next_air = replace(air, density=1.18, wind=(3.5, 0.0, 0.0))
```

Acceleration equals density (kg/m³) times squared airspeed times the
coefficient vector (m²/kg). Include the factor ½, reference area and
inverse mass in the coefficients.

- `scalar` uses one coefficient. Positive values oppose the relative flow.
- `cartesian` uses signed components along fixed world axes.
- `vtc` uses unit relative velocity V, normalized reference × V for T,
  and V × T for C. Negative V gives drag. Parallel flow and reference
  make the frame singular. At zero airspeed the load vanishes.

One RK4 step advances translation and its Jacobian together. Check step
convergence for strong loads or rapid changes. Density, wind and reference are prescribed
independently of the estimate and held over the step. Spatial gradients, moments and stall are outside this model.

For known coefficients use the model directly. For separate coefficient
studies, `air.coefficient_transition(dt)` preserves a constant uncertain
coefficient. Supply `spectral_density=` for diffusion, `increment=` on jump
events or `constant_rate=True` to carry coefficient then rate. Covariances
are 1×1 for scalar and 3×3 for vector loads. At a specified flow,
`load.acceleration_covariance(P)` projects the coefficient block into
acceleration uncertainty. Persistent coefficient errors correlate across
time. Adding this projection as independent step noise loses that correlation.

To learn persistent coefficients, initialize once and reuse the resulting
state at each step. Starting from the PV estimate above,

```python
flight_state = air.initialize(pv, prior=1e-7 * np.eye(3))
flight_state = eskf.predict_motion(
    flight_state, model=next_air, dt=0.02, gyro=(0.0, 0.0, 0.1),
    gyro_std=0.01, gyro_walk_std=0.0002, accel_walk_std=0.001,
)
flight_state = eskf.observe_velocity(flight_state, (0.31, 0.0, -0.2), std=0.05)
along_flow = flight_state.parameters["vtc_v"]
```

The configured coefficients seed the estimate. Prediction then uses
`state.parameters` and propagates its sensitivities through all four RK4
stages. Position and velocity observations can update the coefficients
through cross-covariance. At zero relative airspeed the load carries no
coefficient information. The joint model assumes constant signed coefficients
between corrections, with no positivity constraint. Rate, diffusion and event
transitions above remain separate studies. Keep the same physical coefficient
meaning and reference convention across steps. For a different representation,
marginalize and initialize a new prior or transform the entire joint state.

### Choose a scalar parameter model

For a **known** coefficient, leave it out of the state. For an **unknown
constant**, initialize its prior once. Measurements can still move it via
cross-covariance, including outside a plausible interval. Use a **piecewise
OU** process when a changing estimate should relax back toward a typical
value. This choice belongs to each named parameter and can differ by IMM mode.

```python
from quatops_estimation.parameters import PiecewiseOU

capsule = Aerodynamics.csac(coefficient=0.002, density=1.0)
joint = capsule.initialize(pv, prior=np.array([[0.0001**2]]))
constant_drag = TranslationalDynamics(forces=[capsule])
relaxation = PiecewiseOU(
    lower=0.0019, upper=0.0021, equilibrium=0.002,
    lower_rate=0.2, upper_rate=0.2, spectral_density=1e-12,
)
soft_drag = replace(constant_drag, parameter_models={"drag": relaxation})
step = soft_drag(joint, 0.02)
```

The example uses zero drift inside the interval. Set a positive
`interior_rate` for weak reversion. The exterior rates can differ. Rates
are in s⁻¹ and spectral density is in squared parameter units per second.
Here `drag` is the effective factor Cd A / (2 m), or 1 / (2 β) for
β = m / (Cd A). An interval on β reverses endpoints under this conversion.
Soft bounds allow excursions. Use a separate positive parameterization
if negative values would invalidate a force law.

Each name must already exist in the state and have no force-owned rate.
The model evaluates the deterministic scalar flow at RK stages and splits
it at a mean crossing. The EKF derivative includes crossing-time sensitivity.
Independent scalar variance follows the nominal rate schedule and enters
at step end. This approximates boundary-straddling distributions and omits
within-step diffusion into velocity and position. Shorten prediction
intervals to check convergence. Increasing RK substeps alone only refines
the deterministic flow. See the [paired trials](../../qualification/README.md#effective-drag-comparison).

### Switch between CSAC and CVAC with an IMM

Use `Aerodynamics.csac` for a constant scalar aerospace coefficient
and `Aerodynamics.cvac` for a constant vector aerospace coefficient.
Select `frame="cartesian"` for a fixed world vector or `frame="vtc"` for
flow-relative components. Both constructors use the air model above.
At the same density, positive scalar drag `d` produces the same load as
VTC `(-d, 0, 0)` wherever the VTC frame exists.

Use an interacting multiple model (IMM) bank when the active model is
uncertain. Starting from a 15-error navigation state such as `pv` above,

```python
from functools import partial

from quatops_estimation.imm import Bank, Mode

scalar = Aerodynamics.csac(coefficient=0.01, density=1.0)
vector = Aerodynamics.cvac(
    coefficient=(-0.01, 0.0, 0.0), frame="vtc", density=1.0,
)
enter_scalar = partial(scalar.initialize, prior=np.array([[0.002**2]]))
enter_vector = partial(vector.initialize, prior=np.diag([0.002**2, 0.01**2, 0.01**2]))
bank = Bank(modes=(
    Mode(name="CSAC", model=scalar, state=enter_scalar(pv),
         enter=enter_scalar, probability=0.5),
    Mode(name="CVAC", model=vector, state=enter_vector(pv),
         enter=enter_vector, probability=0.5),
))
bank = bank.predict(
    transition=[[0.97, 0.03], [0.03, 0.97]], dt=0.1, gyro=(0.0, 0.0, 0.0),
    gyro_std=0.01, gyro_walk_std=0.0002, accel_walk_std=0.001,
)
bank = bank.observe_velocity((0.31, 0.0, -0.2), std=0.05)
navigation = bank.estimate()
probabilities = {mode.name: mode.probability for mode in bank.modes}
```

Continue with the returned bank. The fused estimate contains the 15 shared
navigation errors. Each mode retains its own coefficients and covariance.

- Matrix rows are source modes and columns are destinations in bank order.
  The example assumes a 3% chance of switching per 100 ms interval. Adjust
  the matrix when changing sample rate. Identity disables switching.
- Self transitions retain all states and correlations. By default, switches
  marginalize to the shared 15 errors, then call the destination's `enter`
  rule to restore its layout. These examples start fresh coefficient priors.
  Keep captured priors fixed. A different translation model can supply its
  own entry function and independent `process_noise` callable.
- Measurement updates use the predicted Gaussian innovation
  likelihood including its covariance determinant. Supply independent
  measurements once each. A zero-probability mode stays inactive until
  it receives transition mass. Tiny probabilities can round to zero.
- The mixture uses a local rotation mean, transports covariance to that
  tangent and includes between-mode spread. Use concentrated attitudes.
  An ambiguous 180° offset or failure to converge raises `ValueError`.
  Translation-only modes with common gyro inputs and no initial attitude
  coupling cannot resolve attitude errors using velocity alone.

### Share a learned parameter across hypotheses

When only the parameter dynamics change, assign each compatible
`Mode` the same nonempty `state_group`. The bank then mixes the full
joint estimate, including navigation–parameter cross-covariances. This
lets a slow model retain what a faster one learned. Continue to provide
`enter` for augmented modes. It handles switches from other groups.

```python
enter_drag = partial(capsule.initialize, prior=np.array([[0.0001**2]]))
drag_bank = Bank(modes=(
    Mode(name="constant", model=constant_drag, state=joint, probability=0.5,
         state_group="capsule", enter=enter_drag),
    Mode(name="restoring", model=soft_drag, state=joint, probability=0.5,
         state_group="capsule", enter=enter_drag),
))
```

The bank rejects different parameter names, orders or residual acceleration
layouts within a group. You must verify matching units, frames and physical
meaning. For example, capsule and canopy drag have the same key but need
distinct priors. Give them different groups. `Bank.estimate()` still returns
the 15 shared navigation errors. See the [three-hypothesis drag comparison](../../qualification/README.md#interacting-drag-hypotheses)
for conditional coefficient estimates and posterior weights.

### Prescribe mode transitions

Both banks accept `switching=` at construction. A one-step `transition=`
matrix takes precedence and leaves the policy intact for the next call.
Supply one of them. The bank returns a new snapshot after each operation.

For fixed probabilities use the NumPy-only runtime. Both axes follow
`names`, even if the bank orders the modes differently.

```python
from quatops_estimation.imm import GyroControl
from quatops_estimation.switching import FixedTransition, TransitionReport

law = FixedTransition(
    names=("constant", "restoring"),
    probabilities=np.array([[0.97, 0.03], [0.10, 0.90]]),
)
drag_bank = replace(drag_bank, switching=law)
sample = GyroControl(
    gyro=(0.0, 0.0, 0.1), gyro_std=0.01,
    gyro_walk_std=0.0002, accel_walk_std=0.001,
)
reports: list[TransitionReport] = []
drag_bank = drag_bank.advance(sample, dt=0.1, on_transition=reports.append)
drag_bank = drag_bank.observe_velocity((0.31, 0.0, -0.2), std=0.05)
winner = drag_bank.dominant.name
coefficient = drag_bank.parameter("drag", state_group="capsule")
```

Use `predict` with individual gyro arguments for navigation, or with
`control=` for a generic bank. Both accept the same switching policies.
The optional report records mode names, the transition matrix and joint
mass. Sum mass along rows for source probabilities and down columns for
predicted probabilities. Read corrected probabilities from the returned
modes. Pass `on_mode=` to `update` for per-mode innovations, covariance,
NIS, log likelihood and rejection status. The conditional parameter
variance includes spread between hypotheses.

For external configuration and time-based switching, install the
`switching` extra. The following commands assume a checkout.

```sh
python -m pip install ./packages/quatops './packages/quatops-estimation[switching]'
```

Save this example as `switching.json` for the two-mode bank above.

```json
{
  "policy": {
    "kind": "dwell",
    "rows": [
      {"name": "constant", "seconds": 120,
       "destinations": [{"name": "restoring", "probability": 1}]},
      {"name": "restoring", "seconds": 15,
       "destinations": [{"name": "constant", "probability": 1}]}
    ]
  }
}
```

At startup, import `SwitchingConfig` from
`quatops_estimation.switching_config` and parse the file bytes with
`config = SwitchingConfig.model_validate_json(data)`. Use
`drag_bank = replace(drag_bank, switching=config.runtime)` once. Keep
the Pydantic model at the boundary for `model_dump_json()` and use
`SwitchingConfig.model_json_schema()` for tooling. Revalidate edited
documents to rebuild the compiled policy. Mode names must match the bank.

| Kind | Row or stage fields | Timing |
|---|---|---|
| `fixed` | Source `name`, `destinations` with name and probability including self | Once per prediction |
| `rates` | Source `name`, `destinations` with name and `per_second`, excluding self. Empty for absorbing modes | Continuous time |
| `dwell` | Source `name`, mean `seconds`, conditional exit destinations excluding self | Exponential holding times |
| `schedule` | Ordered `stages`, each with `start` in seconds and a fixed, rates or dwell `policy` | Supply `start=` on each prediction and split at events |

Rates and dwell times compile to `ContinuousTimeMarkov`. For dwell
rows, the rate to each destination is its exit probability divided by
the mean holding time. The diagonal cancels the outgoing rates. SciPy
computes exp(dt Q), accounting for multiple possible jumps. This makes
the transition probabilities consistent across sampling intervals.
Changing the prediction cadence can still change numerical integration,
IMM mixing and measurement timing. The schedule's final stage continues
indefinitely.

For state-dependent switching implement `TransitionModel[Mode].matrix`.
It receives the current ordered modes, `dt` and optional `start`.
Return a nonnegative square NumPy matrix in bank order with rows summing
to one. See [state-dependent switching](tests/test_imm.py) and the
[mission phase policy](../../qualification/friendship.py).

See the [switching study](../../qualification/README.md#aerospace-mode-switching)
for a reproducible comparison against individual filters. The
[aerospace benchmark](../../qualification/README.md#aerospace-prediction-benchmark)
compares EKF, CKF, UKF and Davis hybrid through changing density, a coast
outage, lateral loading and recovery.

### Load a navigation configuration

For a first end-to-end example, run the [two-mode consumer](../../qualification/navigation.py).
The [JSON input](../../qualification/navigation.json) selects a coasting
EKF and a quadratic-drag square-root CKF with dwell-time switching.

```sh
python -m pip install ./packages/quatops './packages/quatops-estimation[switching]'
python -m qualification.navigation
```

1. Load bytes with `NavigationConfig.model_validate_json(data)` from
   `quatops_estimation.navigation_config`. Inspect `model_json_schema()`
   for field units and choices. Serialize with `model_dump_json()`.
2. Supply a 15-error `eskf.State` to `setup = config.initialize(prior)`.
   Keep `bank = setup.bank` for the first step. The prior belongs to the
   caller so the same settings can start from different observations.
3. For each interval call `control = setup.control(gyro, dt=dt)`, then
   `bank = bank.advance(control, dt=dt)`. The held rate uses rad/s.
   Recompute the control when the interval changes. For scheduled switching,
   pass the interval start time to `advance`.
4. Fuse available measurements with `bank = bank.update(setup.gps(position))`,
   `setup.velocity(velocity)` or `setup.star(attitude)`. GPS and velocity
   use world axes. The star tracker supplies Hamilton wxyz body-to-world.
   An unconfigured sensor raises `ValueError`.

The file format supports `coast`, `drag` and `gravity` with isotropic
white translation noise. CWCJ requires an independent acceleration prior
standard deviation. Among these modes only gravity provides a hybrid
partition. Use the direct Python interfaces for other force combinations,
sensor correlations, learned parameters or custom policies. Parsed
Pydantic objects stay at the configuration boundary. When editing untrusted
input revalidate the document. Pydantic's `model_copy(update=...)` trusts
its input. The runtime switching cache uses the immutable policy value,
so replacing a policy with another validated one selects the corresponding law.

### Extension examples

Each example uses public types and runs in the estimator test suite.

| Extension | Example and check |
|---|---|
| Aerodynamic force and scalar law | [Linear resistance with a decaying coefficient](tests/test_custom_drag.py) compares velocity and the joint derivative against analytic values. |
| Measurement | [Height sensor](tests/test_measurements.py) checks correction and gating. |
| Switching | [Position-dependent policy](tests/test_imm.py) checks probability transfer and overrides. |
| Different local state dimensions | [Heading and orientation](tests/test_mixture.py) checks common-space projection and covariance. |
| Davis partition | [Conditional prediction](tests/test_hybrid.py) compares marginal cubature with an independent reference. |

A `parameters.ParameterModel` callable takes the initial scalar and elapsed
seconds, including zero at the start of RK integration. Return a
`ParameterStep` with the predicted value, derivative with respect to the
initial scalar and additive variance. See [scalar dynamics](#choose-a-scalar-parameter-model)
for noise timing. Run the [local checks](#verify-a-custom-model) for new
process and observation models before evaluating a full trajectory.

### Choose the filter and covariance form

For navigation, pass a motion model to `filtering.predict`. Choose the
algorithm separately on each prediction and nonlinear observation. This
example continues the joint CVAC estimate above.

```python
from quatops.python import hamilton
from quatops_estimation import filtering

def body_velocity(point: eskf.Nominal) -> hamilton.Vector:
    return hamilton.rotate(hamilton.conjugate(point.attitude), point.velocity)

track = filtering.RootState.from_state(flight_state)
track = filtering.predict(
    track, model=next_air, algorithm="ckf", dt=0.02,
    gyro=(0.0, 0.0, 0.1), gyro_std=0.01,
    gyro_walk_std=0.0002, accel_walk_std=0.001,
)
track = filtering.observe(
    track, (0.3, 0.0, -0.4), expected=body_velocity, std=0.05,
    algorithm="ukf", max_nis=16.0,
)
```

| Algorithm | Prediction | Three-vector observation |
| --- | --- | --- |
| `ekf` | Model supplies a discrete Jacobian | Supply `jacobian=` or use local centered differences |
| `ckf` | 2n cubature points | Same cubature rule |
| `ukf` | 2n + 1 scaled sigma points | Same unscented rule |

Here n is the local error dimension. UKF uses α = 1, β = 2 and κ = 1,
giving positive covariance weights. The sigma points use body-local
rotation perturbations and a local rotation mean. Keep attitude uncertainty
concentrated. An offset reaching π radians is outside this chart.
Additive process covariance is evaluated at the nominal state.

- Pass an `eskf.State` for full covariance. A `filtering.RootState` keeps
  the nominal `point` and a lower triangular `factor` S with P = S Sᵀ.
  Prediction uses QR on propagated columns and noise factors. Correction
  uses joint QR and a local reset. Rank-deficient factors are supported.
  Call `track.full()` when a consumer requires the full covariance.
- Use `filtering.observe_position` and `filtering.observe_velocity` for
  direct world measurements. Both use the linear map. Use
  `filtering.observe_attitude` for a body-to-world quaternion with local
  angular uncertainty in radians. A custom `expected`
  must return three Euclidean components. All three have independent
  measurement noise with the same standard deviation.
- For IMU propagation, `eskf.SpecificForce(accel=..., gravity=..., accel_std=...)`
  holds one starting-body specific-force sample for the interval. Its noise
  affects both position and velocity. The existing `eskf.predict` retains
  its Solà and Van Loan discretizations and independent acceleration prior.
- Each `imm.Mode` can select its own `algorithm` and `square_root=True`
  with an `eskf.MotionModel`. The bank stores full estimates for interaction
  and likelihoods, converting at each factored operation. Use a standalone
  root state for continuous factor storage.

### Mix cubature and linear updates for aerodynamic models

Select `algorithm="hybrid"` for CSAC or CVAC prediction and PVA projection.
Other navigation models can implement `prediction_partition` with every
axis covered and a constant conditional transition for linear axes. For
PVA implement `projection_partition` and optionally `acceleration_response`.
Include position and velocity and sample attitude for body output.
These declarations also work on an `imm.Mode`. Both covariance forms
use the same conditional cubature rule. Keep direct world position and
velocity observations linear.

```python
predicted = filtering.predict(
    track, model=next_air, algorithm="hybrid", dt=0.02,
    gyro=(0.0, 0.0, 0.1), gyro_std=0.01,
    gyro_walk_std=0.0002, accel_walk_std=0.001,
)
corrected = filtering.observe_velocity(predicted, (0.3, 0.0, -0.6), std=0.05)
projected = filtering.project(corrected, model=next_air, frame="world", algorithm="hybrid")
# Only when an independent net acceleration observation is available.
corrected = filtering.observe_acceleration(
    corrected, (0.02, 0.0, -9.8), model=next_air, frame="world", std=0.2,
)
```

The acceleration observation is **net physical acceleration** in m/s².
A raw accelerometer measures specific force. Reusing a sample from prediction,
a derived acceleration sharing the same velocity observations, or a gravity
correction computed with the estimated attitude can violate independence.

| Operation | Cubature coordinates | Analytic or linearized treatment |
| --- | --- | --- |
| RK4 prediction | Velocity, estimated coefficients and any residual acceleration | Initial position enters additively. Gyro and bias errors follow the local EKF. |
| World acceleration or PVA | Velocity (6 points) | Coefficients, residual acceleration and position are affine at each flow. |
| Body acceleration or PVA | Velocity and local attitude (12 points) | The affine terms rotate with each sampled attitude. |
| Direct world position or velocity | None | Exact linear measurement map with joint state correction. |

RK4 changes the flow inside a step, so even a constant uncertain coefficient
can affect the next velocity nonlinearly. With no residual acceleration,
prediction uses 8 points for estimated scalar drag and 12 for an estimated
vector, compared with 32 and 36 for full CKF. These counts exclude the
nominal step used to evaluate the transition and noise.

For a custom observation that reads only a subset of local error coordinates,
pass `algorithm="ckf"` and `active_axes=` to `filtering.observe`. For example,
body velocity depends on world velocity and attitude, axes
`(3, 4, 5, 6, 7, 8)`. Include every coordinate the observation reads.
Omitted coordinates can still receive corrections through cross-covariance.
Choosing a subset is an explicit modeling assumption. Full CKF and reduced
CKF can give different higher-order moments.

### Project a model to position, velocity and acceleration

```python
world = filtering.project(track, model=next_air, frame="world")
body = filtering.project(track, model=next_air, frame="body", algorithm="ckf")
assert body.covariance.shape == (9, 9)
mixed = bank.project(frame="world")
```

Both frames use the **fixed world origin**. Body coordinates apply the
inverse body-to-world rotation to each physical vector. In particular
velocity is Rᵀv and acceleration is Rᵀa. Differentiating Rᵀp would also
introduce rotating-axis terms. Acceleration includes configured external
forces, residual acceleration and the current learned coefficients.
Specific force alone excludes gravity.

The 9×9 covariance follows position, velocity, acceleration order. It
includes correlations with attitude and model parameters, conditional on
the supplied controls and environment. EKF uses a local first-order
projection. CKF and UKF compute moments of the projected samples, so the
mean can differ from projection of the nominal point. The IMM projects
each mode before combining covariance and between-mode spread. Calling
`bank.estimate()` first would discard the model-specific coefficients.

### Supply your own translation model

Subclass `eskf.MotionModel`. Supply an instantaneous acceleration law and
an interval prediction. This coasting example supports the base 15-error
state and runs with either sigma-point method.

```python
class Coast(eskf.MotionModel):
    def acceleration(self, state: eskf.Nominal) -> hamilton.Vector:
        return (0.0, 0.0, 0.0)

    def __call__(self, state: eskf.Nominal, dt: float) -> eskf.Translation:
        if state.dimension != 15 or dt <= 0:
            raise ValueError("Coast requires the base state and a positive step")
        x, y, z = state.position + dt * np.asarray(state.velocity)
        return eskf.Translation(position=(x, y, z), velocity=state.velocity)
```

Use `filtering.predict` with `algorithm="ckf"` or `"ukf"` for a
`Translation` without a Jacobian. For EKF, return `eskf.TranslationStep`
as in `motion.FreeChain`. The default `propagate_many` calls the model
for each sigma point. Override it for vectorization when the batched means
agree with individual predictions in the same order. Existing callable
models still work with `eskf.predict_motion` for EKF prediction.

- Return the **next** world position and velocity and their six discrete
  Jacobian rows with respect to the complete starting error state. Columns
  are position, velocity, local angle, accelerometer bias, gyro bias and
  optional residual acceleration, followed by named model parameters.
- Use `state.with_parameters(means, prior=...)` for independent additive
  parameters. Key insertion order defines covariance order. For correlated
  priors construct `eskf.State` with the entire covariance. Return all next
  parameter values in `TranslationStep.parameters` in the same order.
  Append one Jacobian row per parameter, including identity rows for constants.
  See the conveyor example in `tests/test_motion.py` for a custom model.
- Include gravity, control effects and residual acceleration in the model
  where applicable. Omit `TranslationStep.residual_acceleration` to hold it
  constant. If updated, insert its three output rows after velocity and
  before parameter rows. The bicycle applies it as an interval departure from the
  wheel-derived arc. Drag treats it as additional external acceleration.
- Supply optional `noise=` on the step for a model-specific discrete
  covariance in output order, including cross-blocks (6×6 for PV alone). Additional independent `process_noise=` on the predictor uses
  the same callable interface as IMU prediction. The white-noise kernels
  describe free translation. For disturbances shaped by drag or vehicle
  constraints, discretize them with your model and supply the result once.
- The filter propagates gyro attitude, bias random walks and all cross-blocks.
  Model control noise must be independent of gyro and bias noise. Reusing
  the same noisy input in both predictions violates that assumption.
