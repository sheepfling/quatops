# Project a model to position, velocity and acceleration

[Estimator guide](../README.md#walkthroughs) · [API index](API.md)

Continue from [Choose the filter and covariance form](filtering.md) in the same session.

```python
world = filtering.project(track, model=next_air, frame="world")
body = filtering.project(track, model=next_air, frame="body", algorithm="ckf")
assert body.covariance.shape == (9, 9)
mixed = bank.project(frame="world")
```

Both frames use the **fixed world origin**. Body coordinates apply the
inverse body-to-world rotation to each physical vector. In particular
velocity is Rᵀv and acceleration is Rᵀa. Differentiating Rᵀp would also
introduce rotating-axis terms. Acceleration includes configured external
forces, residual acceleration and the current learned coefficients.
Specific force alone excludes gravity.

The 9×9 covariance follows position, velocity, acceleration order. It
includes correlations with attitude and model parameters, conditional on
the supplied controls and environment. EKF uses a local first-order
projection. CKF and UKF compute moments of the projected samples, so the
mean can differ from projection of the nominal point. The IMM projects
each mode before combining covariance and between-mode spread. Calling
`bank.estimate()` first would discard the model-specific coefficients.

## Supply your own translation model

Subclass `eskf.MotionModel`. Supply an instantaneous acceleration law and
an interval prediction. This coasting example supports the base 15-error
state and runs with either sigma-point method.

```python
class Coast(eskf.MotionModel):
    def acceleration(self, state: eskf.Nominal) -> hamilton.Vector:
        return (0.0, 0.0, 0.0)

    def __call__(self, state: eskf.Nominal, dt: float) -> eskf.Translation:
        if state.dimension != 15 or dt <= 0:
            raise ValueError("Coast requires the base state and a positive step")
        x, y, z = state.position + dt * np.asarray(state.velocity)
        return eskf.Translation(position=(x, y, z), velocity=state.velocity)
```

Use `filtering.predict` with `algorithm="ckf"` or `"ukf"` for a
`Translation` without a Jacobian. For EKF, return `eskf.TranslationStep`
as in `motion.FreeChain`. The default `propagate_many` calls the model
for each sigma point. Override it for vectorization when the batched means
agree with individual predictions in the same order. Existing callable
models still work with `eskf.predict_motion` for EKF prediction.

- Return the **next** world position and velocity and their six discrete
  Jacobian rows with respect to the complete starting error state. Columns
  are position, velocity, local angle, accelerometer bias, gyro bias and
  optional residual acceleration, followed by named model parameters.
- Use `state.with_parameters(means, prior=...)` for independent additive
  parameters. Key insertion order defines covariance order. For correlated
  priors construct `eskf.State` with the entire covariance. Return all next
  parameter values in `TranslationStep.parameters` in the same order.
  Append one Jacobian row per parameter, including identity rows for constants.
  See the conveyor example in `tests/test_motion.py` for a custom model.
- Include gravity, control effects and residual acceleration in the model
  where applicable. Omit `TranslationStep.residual_acceleration` to hold it
  constant. If updated, insert its three output rows after velocity and
  before parameter rows. The bicycle applies it as an interval departure from the
  wheel-derived arc. Drag treats it as additional external acceleration.
- Supply optional `noise=` on the step for a model-specific discrete
  covariance in output order, including cross-blocks (6×6 for PV alone).
  Additional independent `process_noise=` on the predictor uses the same
  callable interface as IMU prediction. The white-noise kernels
  describe free translation. For disturbances shaped by drag or vehicle
  constraints, discretize them with your model and supply the result once.
- The filter propagates gyro attitude, bias random walks and all cross-blocks.
  Model control noise must be independent of gyro and bias noise. Reusing
  the same noisy input in both predictions violates that assumption.
