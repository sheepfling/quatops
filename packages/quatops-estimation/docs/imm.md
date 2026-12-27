# Switch between CSAC and CVAC with an IMM

[Estimator guide](../README.md#walkthroughs) · [API index](API.md)

Continue from [Vehicle motion models](vehicles.md) in the same session.

Use `Aerodynamics.csac` for a constant scalar aerospace coefficient
and `Aerodynamics.cvac` for a constant vector aerospace coefficient.
Select `frame="cartesian"` for a fixed world vector or `frame="vtc"` for
flow-relative components. Both constructors use the [vehicle air model](vehicles.md).
At the same density, positive scalar drag `d` produces the same load as
VTC `(-d, 0, 0)` wherever the VTC frame exists.

Use an interacting multiple model (IMM) bank when the active model is
uncertain. Starting from a 15-error navigation state such as `pv` from [translation](process-models.md),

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

For measured controls, pass `model_for` to `predict` or `advance`. It receives
one active destination at a time **after mixing** and returns its motion
model for this interval. Use the incoming state for position-dependent
controls. Return `mode.model` to keep a model unchanged. Inactive destinations
skip the callback. The [experiment guide](../../../qualification/experiments.md#replay-a-different-bank-on-the-flight)
applies this to an accelerometer-driven mode alongside central gravity.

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

## Share a learned parameter across hypotheses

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
the 15 shared navigation errors. See the [three-hypothesis drag comparison](../../../qualification/README.md#interacting-drag-hypotheses)
for conditional coefficient estimates and posterior weights.

## Prescribe mode transitions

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

Use `grouped_transition` when several hypotheses represent one behavior.
For example, two turning hypotheses should share the same total refresh
mass as one straight-line hypothesis. The following interval always
redraws the group, then selects one member uniformly.

```python
from quatops_estimation.switching import grouped_transition

matrix = grouped_transition(
    ["straight", "turn", "turn"], group_probability=1.0, within_probability=0.0,
)
np.testing.assert_allclose(matrix[0], [0.5, 0.25, 0.25])
```

Labels follow bank order. They are independent of mode names and of
`state_group`, which controls which state coordinates survive a switch.
Pass `available` to restrict groups. Departing groups always redistribute
their mass. For a continuous refresh intensity per second, supply
`-expm1(-rate * dt)` from `math` for each probability at every interval.

For state-dependent switching implement `TransitionModel[Mode].matrix`.
It receives the current ordered modes, `dt` and optional `start`.
Return a nonnegative square NumPy matrix in bank order with rows summing
to one. See [state-dependent switching](../tests/test_imm.py) and the
[mission phase policy](../../../qualification/friendship.py).

See the [switching study](../../../qualification/README.md#aerospace-mode-switching)
for a reproducible comparison against individual filters. The
[aerospace benchmark](../../../qualification/README.md#aerospace-prediction-benchmark)
compares EKF, CKF, UKF and Davis hybrid through changing density, a coast
outage, lateral loading and recovery.

## Load a navigation configuration

For a first end-to-end example, run the [two-mode consumer](../examples/navigation.py).
The [JSON input](../examples/navigation.json) selects a coasting
EKF and a quadratic-drag square-root CKF with dwell-time switching.

```sh
python -m pip install ./packages/quatops './packages/quatops-estimation[switching]'
python packages/quatops-estimation/examples/navigation.py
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

For a custom Python bank, parse just the sensor settings with
`SensorConfig.model_validate_json(data)` from the same module. Calling
`settings.initialize(bank)` supplies a `NavigationSetup` that retains your
existing models, priors and switching policy. See the
[two-mode flight](../../../qualification/experiments.md#replay-a-different-bank-on-the-flight)
for direct construction.

The file format supports `coast`, `drag`, `gravity` and `bicycle` with isotropic
white translation noise. CWCJ requires an independent acceleration prior
standard deviation. Among these modes only gravity provides a hybrid
partition. The [road document](../../../qualification/road_imm.json)
supplies the native `KinematicBicycle` under `controls`. Wheelbase uses
meters, speed uses m/s and steering uses radians, positive to the left.
Speed and steering deviations describe independent per-sample uncertainty.

Use the direct Python interfaces for other force combinations,
sensor correlations, learned parameters or custom policies. Parsed
Pydantic objects stay at the configuration boundary. When editing untrusted
input revalidate the document. Pydantic's `model_copy(update=...)` trusts
its input. The runtime switching cache uses the immutable policy value,
so replacing a policy with another validated one selects the corresponding law.

## Extension examples

Each example uses public types and runs in the estimator test suite.

| Extension | Example and check |
|---|---|
| Aerodynamic force and scalar law | [Linear resistance with a decaying coefficient](../tests/test_custom_drag.py) compares velocity and the joint derivative against analytic values. |
| Measurement | [Height sensor](../tests/test_measurements.py) checks correction and gating. |
| Switching | [Position-dependent policy](../tests/test_imm.py) checks probability transfer and overrides. |
| Different local state dimensions | [Heading and orientation](../tests/test_mixture.py) checks common-space projection and covariance. |
| Davis partition | [Conditional prediction](../tests/test_hybrid.py) compares marginal cubature with an independent reference. |

A `parameters.ParameterModel` callable takes the initial scalar and elapsed
seconds, including zero at the start of RK integration. Return a
`ParameterStep` with the predicted value, derivative with respect to the
initial scalar and additive variance. See [scalar dynamics](vehicles.md#choose-a-scalar-parameter-model)
for noise timing. Run the [local checks](verification.md#verify-a-custom-model) for new
process and observation models before evaluating a full trajectory.
