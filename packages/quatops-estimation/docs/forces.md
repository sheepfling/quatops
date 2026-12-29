# Compose forces

[Estimator guide](../README.md#walkthroughs) · [API index](API.md)

Choose the motion law for the mean first. In a planet-centered inertial
frame use central gravity for two-body coast. Add J₂ for an axisymmetric
perturbation about z. For measured IMU specific force in a local constant
gravity frame, use [inertial navigation](navigation.md#inertial-navigation).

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

vehicle = replace(
    satellite, position=(radius + 8000., 0., 0.), velocity=(40., 500., 0.)
)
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
  See [scalar dynamics](vehicles.md#choose-a-scalar-parameter-model) for soft bounds.
- Choose [process noise](process-models.md#choose-a-translation-process-noise-model) separately.
  A residual acceleration state adds to the force sum once. Existing
  free-chain noise is an additive discrete approximation under nonlinear
  forces. The RK4 state transition propagates prior covariance through the
  coupled dynamics. Uncertainty in prescribed inputs is excluded.
- For a custom term implement `forces.Force.evaluate(state, elapsed)`.
  Return `ForceEvaluation` with world acceleration and its 3 × state.dimension
  Jacobian in [local error order](navigation.md#inertial-navigation). Exclude the shared
  residual. Override `dependencies` only when you can bound every state axis
  that can influence the term throughout a step. Hybrid samples all axes by
  default. See the [spring example and derivative checks](../tests/test_forces.py)
  and [three-orbit outage study](../../../qualification/README.md#orbital-coast).

## Estimate thrust and mass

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
- See the [scheduled IMM mission](../../../qualification/README.md#synthetic-friendship-7-replay)
  for model entry, noisy corrections and a complete simulated descent.
