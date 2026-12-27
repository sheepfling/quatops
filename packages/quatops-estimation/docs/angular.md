# Estimate body rates through gyro outages

[Estimator guide](../README.md#walkthroughs) · [API index](API.md)

Continue from [Use an independent acceleration model](process-models.md) in the same session.

Use the ordinary gyro-driven predictor when the IMU supplies the rotation
increment. To predict through gaps, initialize latent body rates and use the
gyro as a measurement exactly once. This example uses a rotating thrust load
so angular uncertainty also affects velocity and position.

```python
from quatops_estimation.angular import BodyRate, ConstantRate, RigidBody
from quatops_estimation.forces import BodyThrust, TranslationalDynamics
from quatops_estimation.imm import Bank, Mode

drift = ConstantRate(spectral_density=1e-5)
turn = RigidBody(inertia=(2., 3., 4.), torque=(0., 0., 2.), spectral_density=1e-5)
laws = {"drift": drift, "turn": turn}
load = TranslationalDynamics(forces=[BodyThrust(thrust=(3., 0., 0.), mass=2.)])

def enter_rates(state: eskf.State) -> eskf.State:
    return drift.initialize(state, rate=(0., 0., 0.), prior=0.01 * np.eye(3))

rates = Bank(modes=tuple(
    Mode(name=name, state=enter_rates(base), model=load, probability=0.5,
         enter=enter_rates, state_group="rates")
    for name in laws
))
rates = rates.predict_angular(
    rotation=lambda mode: laws[mode.name], transition=[[.99, .01], [.01, .99]],
    dt=.02, gyro_walk_std=.0002, accel_walk_std=.001,
)
# Omit this update when the sensor is unavailable.
rates = rates.update(BodyRate(gyro=(0., 0., .01), covariance=1e-4 * np.eye(3)))
```

For an interval gyro instead of a point sample, call
`law.predict_increment(state, model=load, dt=dt, delta_angle=delta_angle, gyro_noise=Q)`
on an initialized angular law. Supply the measured body rotation vector in
radians and a 6×6 joint sensor covariance ordered delta angle then gyro bias
increment. The filter conditions the endpoint and mean rate on shared
angular disturbances and correlated bias innovations. The result includes
`state`, `mean_rate` (rad/s) and `nis`. Consume each sample once. During a
gyro outage call `law.predict` with the bias walk strengths instead.
See the [matched flight comparison](../../../qualification/README.md#compare-rotational-predictors).

When a sensor reports an integrated body angle, use one bank operation
for prediction and gyro evidence. For example, the following interval is
20 ms long. The first three standard deviations are in rad and the final
three describe the gyro bias change in rad/s.

```python
Q = np.diag(np.repeat([2e-4, 3e-5], 3) ** 2)
rates = rates.predict_increment(
    rotation=lambda mode: laws[mode.name],
    transition=[[.99, .01], [.01, .99]],
    dt=.02, delta_angle=(0., 0., .0002), gyro_noise=Q, accel_walk_std=.001,
)
```

For a missing interval call `predict_angular` without a gyro update.
For a point sample use the earlier `BodyRate` example. Never fuse the
same sample twice. Pass `on_mode` to `predict_increment` to inspect
each mode's innovation, NIS and log likelihood before weight normalization.
For one angular law, `law.increment_diagnostics` returns those diagnostics
with a `GyroUpdate` as its state. Prefer `law.predict_increment` when only
the posterior, mean rate and NIS are needed.

The two modes share `omega_x`, `omega_y`, `omega_z` in rad/s. For
`ConstantAngularAcceleration`, provide an additional `acceleration` vector
in rad/s² and a 6×6 rate then acceleration prior. Give that layout its own
state group and entry rule. Cross-group switches retain the 15-state
navigation marginal. Initialize any translation parameters before angular
ones. Reserve `omega_*` and `alpha_*` for the angular law.

This path supports full covariance EKF prediction with analytic translation
derivatives. Angular noise uses a local white acceleration or jerk chain.
The predictor holds the midpoint body rate through the translation step.
Split long intervals and changes in torque. For a custom law subclass
`AngularModel` and supply acceleration and its local Jacobian. See the
[rotating thrust and dropout tests](../tests/test_angular.py).
