# Custom state spaces and Davis partitions

[Estimator guide](../README.md#walkthroughs) · [API index](API.md)

Use `quatops_estimation.inference` when you own the dynamics or state
layout. The navigation examples below are optional. A point can be a
quaternion, vector or domain record. Its error dimension comes from
`space.minus(point, point)`. Keep points stable while in use. Estimates
snapshot the lower covariance factor and retain the point by reference.

For example, a motor has a speed and an additive sensor drift. Only speed
enters the nonlinear drag term. Both inputs affect the speed reading.
The disturbance law can change independently of the dynamics.

```python
import numpy as np
from dataclasses import dataclass
from quatops_estimation.inference import (
    Estimate, EuclideanSpace, NoiseFactor, Observation, Partition,
    ProcessModel, predict, update,
)

class Motor(ProcessModel[np.ndarray, float]):
    def propagate(self, point: np.ndarray, control: float, dt: float) -> np.ndarray:
        speed, drift = point
        return np.array([speed + dt * (control - 0.01 * speed * abs(speed)), drift])

    def partition(self, point: np.ndarray) -> Partition:
        return Partition(nonlinear=(0,), linear=(1,))

    def linear_response(
        self, point: np.ndarray, control: float, dt: float,
        reference: np.ndarray, directions: np.ndarray,
    ) -> np.ndarray:
        # Conditional drift increments pass through unchanged.
        return directions

def disturbances(point: np.ndarray, control: float, dt: float) -> NoiseFactor:
    return NoiseFactor(
        columns=np.sqrt(dt) * np.diag([0.1 + 0.01 * abs(control), 0.02])
    )

@dataclass(frozen=True, kw_only=True)
class SpeedReading(Observation[np.ndarray]):
    measured: float

    def residual(self, point: np.ndarray) -> np.ndarray:
        return np.array([self.measured - point.sum()])

    def noise(self, point: np.ndarray) -> np.ndarray:
        return np.array([[0.04]])

    def jacobian(self, point: np.ndarray) -> np.ndarray:
        return np.array([[1.0, 1.0]])

motor = Estimate(
    space=EuclideanSpace(), point=np.array([5.0, 0.0]), factor=np.diag([0.3, 0.1]),
)
predicted_motor = predict(
    motor, model=Motor(), control=0.5, dt=0.1, noise=disturbances, algorithm="hybrid",
)
corrected_motor = update(predicted_motor, SpeedReading(measured=5.1)).state
```

- **Geometry.** Use `AttitudeSpace()` for a Hamilton wxyz quaternion with
  three body-local errors. For a composite state implement `StateSpace[T]`
  with injection (`plus`), difference (`minus`) and the tangent transport
  matrix after injection (`reset`). The default mean iterates in that chart.
  [The rotor test](../tests/test_inference.py) places attitude between speed
  and drift. `filtering.NavigationSpace()` supports existing `eskf.Nominal`
  layouts. Use `filtering.as_estimate(nav)` to bring an existing full or
  square-root navigation state into generic inference. Choose the common
  state explicitly for a generic IMM.
- **Noise.** The optional process law receives the prior, control and interval
  once per prediction. Return a discrete covariance in output error order,
  rectangular `NoiseFactor` columns or `ContinuousNoise` with frozen F, G and
  spectral density for Van Loan integration (install the `van-loan` extra).
  Each is additive and independent of the prior error. An observation supplies
  positive definite noise or a lower Cholesky factor at the prior. Correlated
  channels belong in a joint observation.
- **Algorithms.** Choose `ekf`, `ckf`, `ukf` or `hybrid` independently on
  prediction, projection and update. EKF defaults to centered differences.
  Euclidean and navigation spaces scale each additive step by the larger
  of one and the absolute coordinate value. Angular differences stay local.
  Custom spaces can override `difference_steps(point)` to supply one finite,
  positive perturbation per local axis. Prefer analytic Jacobians when the
  function varies sharply over the default steps. Measurement
  Jacobians differentiate the prediction, while residuals subtract it.
  Use `project` to map a point and its uncertainty into another space.
- **Davis partitions.** Declare ordered local error indices per operation.
  For k nonlinear axes the rule samples 2k lifted points (one central
  point when k is zero). At each point the map must be affine in the linear
  directions in the chosen charts. Omitted directions must leave the output
  unchanged. A state carried forward unchanged is a **linear input**.
  The QR lift keeps cross-correlations. The optional `linear_response`
  returns output increments for the supplied columns, expressed in the
  output mean chart. Without it the rule evaluates one additional affine
  increment per linear column per point. Prefer full CKF when unsure.
  Check the partition against independent moments and representative data.
