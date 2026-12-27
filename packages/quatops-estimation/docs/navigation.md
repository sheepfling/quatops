# Inertial navigation

[Estimator guide](../README.md#walkthroughs) · [API index](API.md)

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

## GPS and star-tracker updates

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
