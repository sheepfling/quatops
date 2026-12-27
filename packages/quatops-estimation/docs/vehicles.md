# Vehicle motion models

[Estimator guide](../README.md#walkthroughs) · [API index](API.md)

Continue from [Estimate body rates through gyro outages](angular.md) in the same session.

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

### Prescribe changing air conditions and directional loads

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

## Choose a scalar parameter model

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
the deterministic flow. See the [paired trials](../../../qualification/README.md#effective-drag-comparison).
