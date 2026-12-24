# QuatOps Estimation

Estimate body-to-world Hamilton **wxyz** attitude and body gyro bias with a
multiplicative extended Kalman filter. Requires Python 3.12+. Install both
local distributions from the repository root in a virtual environment.

```sh
python -m pip install ./packages/quatops ./packages/quatops-estimation
```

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
