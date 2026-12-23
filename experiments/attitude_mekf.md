# Attitude and gyro bias with a multiplicative EKF

Run the stationary example and the independent tests from a development checkout.

```sh
.venv/bin/python experiments/run.py attitude-mekf
.venv/bin/python -m pytest -q tests/test_attitude_mekf.py
```

The example starts tilted with an incorrect heading. A stationary gyro
reports a constant bias. Two nonparallel world vectors are observed in the
body every tenth sample. The filter uses the resulting attitude residuals
to estimate the bias through the attitude–bias cross covariance. The example
has no injected noise. The tests also simulate a moving body with noisy
measurements and a fixed random seed.

## What the filter estimates

[The experiment](attitude_mekf.py) keeps a unit Hamilton **wxyz** quaternion
that maps body vectors into world coordinates and a three-axis gyro bias.
The Kalman step operates on a six-dimensional error. The first three
coordinates are local rotation errors in radians, the last three are additive
body gyro bias errors in rad/s. The covariance is 6×6. The quaternion
increment multiplies on the right, so the true orientation is
`q ⊗ Exp(δθ)`. This local convention must be used consistently during
prediction, measurement, injection and reset.

```python
import numpy as np

from experiments.attitude_mekf import State, observe_vector, predict

estimate = State(
    attitude=(1.0, 0.0, 0.0, 0.0),
    bias=(0.0, 0.0, 0.0),
    covariance=np.diag([0.1**2] * 3 + [0.02**2] * 3),
)
estimate = predict(
    estimate, (0.01, -0.02, 0.015), dt=0.01,
    gyro_std=0.002, bias_walk_std=0.0001,
)
estimate = observe_vector(
    estimate, world=(0, 0, 1), body=(0, 0.01, 0.99995), std=0.01,
)
```

Use one prediction per gyro interval. Supply a positive duration in seconds,
a **per-sample** rate standard deviation in rad/s and a bias random walk
in (rad/s)/√s. A gyro noise density requires conversion to sample statistics
for the sensor bandwidth. All noise parameters are isotropic.

Use corrections at the measurement time. A vector and its per-axis standard
deviation must have consistent physical units. One vector cannot resolve
rotation around itself. A raw accelerometer measures specific force, so
treating it as a fixed world reference during translation can bias the estimate.
For an independent attitude observation, use `observe_attitude` with a
body-to-world quaternion and a local angular standard deviation in radians.
Avoid counting the same sensor information twice.

## Equation map and implementation choices

Equation numbers refer to [Joan Solà, 2017, arXiv v1](https://arxiv.org/pdf/1711.02508v1#page=60).
The study uses the attitude and gyro-bias blocks of the local ESKF in §§5–6.

| Step | Source | Implementation and check |
| --- | --- | --- |
| Predict nominal attitude | (260c,e) | Hold the bias-corrected rate constant and compose the increment on the right. Test a noncommuting turn against SciPy. |
| Predict covariance | (261c,e), (263), (265), (269) | Transport angle error by the inverse increment. Use the first-order bias coupling `−I Δt` for short steps, with independent noise variances `gyro_std² Δt²` and `bias_walk_std² Δt`. Check the blocks separately. |
| Observe and correct | (272–278), §6.1 footnote on Joseph form | Solve the innovation system and update covariance in Joseph form. Compare against a separate information-form posterior. |
| Inject and reset | §§6.2–6.3, (285–294) | Use body `boxplus`, add the bias correction, and transport the full covariance. The next error mean is implicitly zero. |

The two observation models are QuatOps choices. For a world vector the
prediction is `v = R(q)ᵀ world`. Its local derivative is **positive**
`[v]×` because `Exp(−δθ) v ≈ v + v × δθ`. For attitude measurements
the innovation is body `boxminus(measured, estimate)` with a local identity
angle block. Quaternion sign changes preserve the measured orientation.

The reset uses the SO(3) right Jacobian at the injected increment.
Its first-order expansion is Solà's `I − [δθ]×/2` in (294).
The [tests](../tests/test_attitude_mekf.py) differentiate the actual
re-centering map and the vector measurement with independent SciPy rotations.

This checkout-only study assumes small errors and synchronized, independent
observations. It has no outlier rejection, sensor calibration, or real IMU
qualification. It omits position, velocity, accelerometer bias and gravity
estimation. These checks are separate from the published operation catalog.
