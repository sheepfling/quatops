# Mix models in a common space

[Estimator guide](../README.md#walkthroughs) · [API index](API.md)

Continue from [Verify a custom model](verification.md) in the same session.

Use `quatops_estimation.mixture.Bank` for any common point type. For
example, the motor from [the custom process](inference.md) can switch
between two disturbance levels. `shared_mode` supplies the identity maps
when all hypotheses use the same coordinates and observations.

```python
from quatops_estimation import mixture

quiet = mixture.shared_mode(
    name="quiet", probability=0.8, state=motor, model=Motor(),
    algorithm="hybrid", noise=disturbances,
)
rough = mixture.shared_mode(
    name="rough", probability=0.2, state=motor, model=Motor(),
    algorithm="ckf", noise=lambda x, u, dt: np.diag([1.0, 0.04]) * dt,
)
motors = mixture.Bank(modes=(quiet, rough))
motors = motors.predict(
    transition=[[0.95, 0.05], [0.1, 0.9]], control=0.5, dt=0.1,
)
events = []
motors = motors.update(SpeedReading(measured=5.1), on_mode=events.append)
for event in events:
    print(event.state.name, event.nis, event.accepted)
fused = motors.estimate()
probabilities = {mode.name: mode.probability for mode in motors.modes}
```

Both `mixture.Bank.update` and `imm.Bank.update` accept an optional
`on_mode` callback. It receives the actual `Update` once per active mode,
in bank order, including rejected observations. The event contains the
innovation, its covariance, NIS, log likelihood and local state. Read
the prior weight from `event.state.probability` and the new weight from
the returned bank. Use a fresh list per observation or consume events
directly to avoid retaining state history. Callback exceptions propagate.

Continue with the returned bank. The fused estimate is a summary. Each
hypothesis retains its own posterior. Transition rows are sources, columns
are destinations, and each row sums to one for the chosen time interval.

For different layouts, use `mixture.Mode` and supply three functions.

| Function | Contract |
|---|---|
| `export(local)` | Project a local estimate into the common space with its covariance. |
| `enter(common)` | Construct a destination estimate, including a prior for missing dimensions and any known correlations. |
| `sensor(data)` | Interpret the same reading as an `Observation` of the local point. |

On a switch the destination receives `enter(source.common())`. Staying in
the same mode preserves the full local state. The bank mixes in destination
coordinates before prediction. To fuse outputs it mixes common estimates
using the space's mean and inverse reset transport, including between-mode
spread. Keep all points in one unambiguous chart with nonsingular reset
matrices. Use a consistent common space class, dimension, axes and units.
The bank checks type and size when combining estimates. Coordinate meanings
and the validity of each mapping remain the model author's responsibility.

All active modes must score the same measurement in the same coordinates
and units. A gate gives rejected modes zero probability. If all reject, the
original bank is returned. A later transition can revive inactive modes.
See the [scalar heading and quaternion switch](../tests/test_mixture.py)
for a local heading chart and the [navigation IMM](imm.md#switch-between-csac-and-cvac-with-an-imm)
for the specialized 15-coordinate `imm.Bank` convenience API.
