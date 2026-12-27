# Choose the filter and covariance form

[Estimator guide](../README.md#walkthroughs) · [API index](API.md)

Continue from [Switch between CSAC and CVAC with an IMM](imm.md) in the same session.

For navigation, pass a motion model to `filtering.predict`. Choose the
algorithm separately on each prediction and nonlinear observation. This
example continues the joint CVAC estimate from [vehicle motion](vehicles.md).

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

## Mix cubature and linear updates for aerodynamic models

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
