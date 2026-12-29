# Attitude and gyro bias

[Estimator guide](../README.md#walkthroughs) · [API index](API.md)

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
as attitude error. See the [startup and outage replays](../../../qualification/README.md#nonlinear-stress-replay).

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
