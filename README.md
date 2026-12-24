# QuatOps

Tested Hamilton and JPL quaternion operations for Python tuples and NumPy
batches, with separate attitude and inertial navigation filters.

| Project | Python | Start here |
|---|---|---|
| [quatops](packages/quatops/README.md) | 3.9+ | [Choose an operation](packages/quatops/docs/operations.md) for rotations, composition, interpolation and Jacobians |
| [quatops-estimation](packages/quatops-estimation/README.md) | 3.12+ | Attitude MEKF and [15-state inertial ESKF](packages/quatops-estimation/README.md#inertial-navigation) using Hamilton wxyz |
| [Qualification](qualification/README.md) | 3.12+ | Compare covariance propagation and test consistency with synthetic IMU data |

## Quick start

Run from the repository root in a virtual environment. Choose one install.

```sh
# Scalar operations
python -m pip install ./packages/quatops
# Scalar and vectorized operations
python -m pip install './packages/quatops[numpy]'
# Both libraries
python -m pip install ./packages/quatops ./packages/quatops-estimation
```

**Use Hamilton for new code.** A positive quarter turn about z sends x to y.

```python
from math import pi
from quatops.python import hamilton

q = hamilton.from_rotvec((0, 0, pi / 2))
y = hamilton.rotate(q, (1, 0, 0))
```

For batches use `quatops.numpy.hamilton.wxyz`. When integrating existing data,
check [algebra, storage, axis and transform direction](packages/quatops/docs/API.md#convention-storage-and-rotation)
independently. Scalar-last storage alone cannot identify JPL multiplication.

## Find a tested implementation

Search the [JSON catalog](packages/quatops/docs/operations.json) before
implementing quaternion math. The query needs only the standard library.

```sh
python3 -m scripts.core_catalog --find rotate --convention Hamilton --representation numpy --order wxyz --axis last
```

See the [agent guide](llms.txt), [Solà and JPL notes](packages/quatops/references/README.md)
and [verification guide](packages/quatops/docs/contributing/VERIFICATION.md).

## Local CI

```sh
python3 -m scripts.ci
python3.12 -m scripts.ci --package quatops-estimation
python3.12 -m scripts.ci qualification
```

The first command checks QuatOps and creates `packages/quatops/.venv`.
The second builds and tests the two wheels in isolation. Only the third
installs `imu-error-model`, in `.venv-qualification`.

## Updating an existing checkout

Replace `pip install .` with `pip install ./packages/quatops`. Reinstall editable
dependencies with `python -m pip install -e ./packages/quatops`. For Git URLs,
append `#subdirectory=packages/quatops` after the revision. See the
[install examples](packages/quatops/README.md#install). Python imports are unchanged.
