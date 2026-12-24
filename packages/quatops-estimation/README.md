# QuatOps Estimation

Use `mekf` for attitude and gyro bias, or [`eskf`](#inertial-navigation)
for position, velocity, attitude and both IMU biases. Both use body-to-world
Hamilton **wxyz** and local angle errors. Requires Python 3.12+. Install both
local distributions from the repository root in a virtual environment.

```sh
python -m pip install ./packages/quatops ./packages/quatops-estimation
```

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

For the equations, simulation setup and consistency checks see
`qualification/README.md` in the checkout. The simulator is a test dependency.

## Reject a suspect measurement

All observation functions accept an optional `max_nis`. Compare the returned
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
are in bias units per √s. All observations use positive isotropic per-axis
standard deviations. Choose these numbers from the sensor model.

Position and velocity observations refer to the IMU origin in world axes.
Use `eskf.observe_attitude` for independent orientation measurements.
Apply observations at their timestamp, splitting prediction intervals as
needed. Sequential updates assume independent measurement errors. Do not
reuse the propagation sample as independent aiding.

The default `sola` covariance step needs NumPy. Use `method="van_loan"`
with the `van-loan` extra for frozen continuous dynamics. Both use the same
start-of-interval nominal integration. Gravity estimation, Earth rotation,
lever arms and delayed measurements are outside this model.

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
