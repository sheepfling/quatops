# Use an independent acceleration model

[Estimator guide](../README.md#walkthroughs) · [API index](API.md)

Continue from [Inertial navigation](navigation.md) in the same session.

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

## Choose a translation process-noise model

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

## Choose the state separately from the noise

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

## Switch translation models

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
