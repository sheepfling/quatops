# QuatOps Estimation research

This checkout project stress-tests QuatOps in attitude and navigation filters.
It exercises quaternion propagation, local rotation errors, Jacobians and
covariance resets under noisy measurements and sensor outages. The
[qualification studies](../../qualification/README.md) compare estimates
against simulated truth.

Install locally to reproduce or extend the experiments. Interfaces may change
as the studies evolve. For reusable quaternion operations, start with
[QuatOps core](../quatops/README.md).

Use `mekf` for attitude and gyro bias, or [`eskf`](docs/navigation.md#inertial-navigation)
for position, velocity, attitude and both IMU biases. Both use body-to-world
Hamilton **wxyz** and local angle errors. Requires Python 3.12+. Install both
local distributions from the repository root in a virtual environment.

```sh
python -m pip install ./packages/quatops ./packages/quatops-estimation
```

## Choose an entry point

| I need to | Start with |
|---|---|
| Estimate attitude and gyro bias | [`mekf`](docs/attitude.md#attitude-and-gyro-bias) |
| Integrate an accelerometer and gyro with known gravity | [`eskf`](docs/navigation.md#inertial-navigation) |
| Fuse GPS or an independent attitude fix | [`filtering.update`](docs/navigation.md#gps-and-star-tracker-updates) |
| Supply my own state, dynamics, noise or sensor | [`inference`](docs/inference.md#custom-state-spaces-and-davis-partitions) |
| Combine gravity, thrust and air loads | [Force composition](docs/forces.md#compose-forces) |
| Compare filter accuracy and cost | [Paired Monte Carlo trials](docs/verification.md#compare-filter-rules) |
| Configure a complete navigation bank from JSON | [Load a navigation configuration](docs/imm.md#load-a-navigation-configuration) |
| Handle missing gyro samples or fuse measured angle increments | [Angular prediction](docs/angular.md#estimate-body-rates-through-gyro-outages) |
| Run paired qualification and generate diagnostics | [Flight studies](../../qualification/README.md#flight-qualification-checklist) |
| Prescribe mode transitions | [Named switching policies](docs/imm.md#prescribe-mode-transitions) |
| Switch between models | [Generic IMM](docs/mixture.md#mix-models-in-a-common-space) or [navigation IMM](docs/imm.md#switch-between-csac-and-cvac-with-an-imm) |
| Select EKF, CKF, UKF or square-root storage | [Filter selection](docs/filtering.md#choose-the-filter-and-covariance-form) |
| Get physical position, velocity and acceleration | [PVA projection](docs/projection.md#project-a-model-to-position-velocity-and-acceleration) |

Every prediction and correction returns a new estimate or the unchanged
prior. Assign the result. For a diagnostic update continue with
`result.state`. Keep a model bank intact between calls. Examples within
each track run in order.

## Walkthroughs

Choose a track. Run its examples in order in a fresh interpreter.

### Attitude

1. [Attitude and gyro bias](docs/attitude.md)

### Generic estimation

1. [Custom state spaces and Davis partitions](docs/inference.md)
1. [Verify a custom model](docs/verification.md)
1. [Mix models in a common space](docs/mixture.md)

### Force composition

1. [Compose forces](docs/forces.md)

### Coupled navigation

1. [Inertial navigation](docs/navigation.md)
1. [Use an independent acceleration model](docs/process-models.md)
1. [Estimate body rates through gyro outages](docs/angular.md)
1. [Vehicle motion models](docs/vehicles.md)
1. [Switch between CSAC and CVAC with an IMM](docs/imm.md)
1. [Choose the filter and covariance form](docs/filtering.md)
1. [Project a model to position, velocity and acceleration](docs/projection.md)

## Development

Use the [API index](docs/API.md) or [agent guide](llms.txt) to locate an implementation.
For standalone examples, run [attitude estimation](examples/demo.py) or
[configured navigation](examples/navigation.py) with the switching extra.
The attitude demo needs only the base install.

From the repository root run
`python3.12 -m scripts.ci --package quatops-estimation quick` for editable
tests or omit `quick` to test installed wheels.
See the [contributor guide](docs/contributing.md) for dependencies and compatibility checks.
