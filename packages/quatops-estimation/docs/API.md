# Estimator API

Import public modules from `quatops_estimation`. Each module's `__all__`
defines its supported names. The [JSON catalog](catalog.json) lists starting
points for every public module, its guide and test files. Paths are relative
to the estimator project. Read the constraints before choosing an algorithm.
Algorithm and storage lists describe module capabilities. Individual operations
can have narrower contracts.

## Choose the state first

| State or operation | Entry point | Contract |
|---|---|---|
| Attitude and gyro bias | [mekf.State](attitude.md) | Six local errors, body rates in rad/s |
| Inertial navigation | [eskf.State](navigation.md) | World position and velocity, local attitude error, accelerometer and gyro bias |
| Custom state geometry | [inference.StateSpace](inference.md) | Define local differences and injection, then supply dynamics and observations |
| Measurement correction | [filtering.update](navigation.md#gps-and-star-tracker-updates) | Continue with the returned state and inspect innovation diagnostics |
| Full or factored covariance | [filtering](filtering.md) | EKF, cubature, unscented and supported hybrid operations |
| Navigation model competition | [imm.Bank](imm.md) | Keep the bank between epochs and use its estimate for reporting |
| Other state spaces | [mixture.Bank](mixture.md) | Map each hypothesis into a common space |
| Verification | [verification](verification.md) | Check derivatives and replay against independently generated truth |

Attitudes are body-to-world Hamilton wxyz. Covariances describe local errors.
Use radians internally. Correct a measurement once, including integrated
gyro samples. Follow the [walkthroughs](../README.md#walkthroughs) for
frame, noise, timing and initialization contracts.

## Search by capability

From the repository root, list hybrid filter entry points and their tests.

```sh
jq '.[] | select((.algorithms // []) | index("hybrid")) |
    {module,entry_points,constraint,tests}' \
    packages/quatops-estimation/docs/catalog.json
```

The catalog is checkout data. Imports and numerical operations never read it.
The [public API test](../tests/test_public_api.py) checks catalog membership,
entry points and evidence paths. Run the linked tests for behavioral evidence.
