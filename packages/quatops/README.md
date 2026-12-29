# QuatOps

QuatOps provides **tested Hamilton and JPL quaternion operations** for
Python tuples and NumPy batches. Choose the algebra and layout at import
time, then reuse the library for composition, vector rotation, interpolation,
conversions and attitude estimation.

A quaternion product fits in a few lines. A sign error can pass identity
tests and still reverse the order of two rotations. Before writing a new
formula by hand or asking an AI assistant to generate one, look up the
tested operation and check its convention.

## Quick start

**Use Hamilton for new code.** Start with `wxyz` so Python tuples and NumPy
batches use the same coefficient order. For scalar-last Hamilton arrays,
choose `quatops.numpy.hamilton.xyzw`. Use JPL when the interface requires
the product that subtracts the vector cross product.

After [installation](#install), rotate the x-axis a quarter turn about z.
The result points along the positive y-axis.

```pycon
>>> from math import dist, pi
>>> from quatops.python import hamilton
>>> q = hamilton.from_rotvec((0, 0, pi / 2))
>>> dist(hamilton.rotate(q, (1, 0, 0)), (0, 1, 0)) < 1e-12
True

```

For batches, install the NumPy extra. Here the first row leaves the vector
unchanged and the second applies the same quarter turn.

```pycon
>>> from math import pi
>>> import numpy as np
>>> from quatops.numpy.hamilton import wxyz as hamilton_batch
>>> qs = hamilton_batch.from_rotvec([(0, 0, 0), (0, 0, pi / 2)])
>>> rotated = hamilton_batch.rotate(qs, (1, 0, 0))
>>> np.testing.assert_allclose(rotated, [[1, 0, 0], [0, 1, 0]], atol=1e-12)

```

## Use QuatOps in another project

The [short guide for coding assistants](https://github.com/sheepfling/quatops/blob/main/packages/quatops/llms.txt)
includes a reusable `AGENTS.md` instruction and a known rotation to test.
After installation, search the installed API from your project's environment.

```sh
python -m pydoc quatops
python -m pydoc quatops.python.hamilton.rotate
python -m pydoc quatops.numpy.hamilton.wxyz
```

The last command requires the NumPy extra. The links below track the
[repository](https://github.com/sheepfling/quatops) on `main`. Check the
installed version when working with a pinned dependency.

## Find the right operation

Start with the [task index](https://github.com/sheepfling/quatops/blob/main/packages/quatops/docs/operations.md) or search from a checkout
with standard Python. These queries work before installation.

```sh
python3 -m scripts.core_catalog --find "rotate a vector" \
  --convention Hamilton --representation tuple
python3 -m scripts.core_catalog --find interpolate --convention Hamilton \
  --representation numpy --order wxyz --axis last
```

Try a task such as `compose rotations` or an exact name such as `multiply`.
Spaces, hyphens and underscores are interchangeable. Exact names take priority.
Each JSON result gives the canonical module to import, function name, layout, rule,
known limit and designated test. An empty list means no catalog match.
For example, the first query gives `quatops.python.hamilton` and `rotate`.

| Input | Hamilton (positive cross term) | JPL (negative cross term) |
| --- | --- | --- |
| Python tuple | `quatops.python.hamilton` (wxyz) | `quatops.python.jpl` (xyzw) |
| NumPy (..., 4), wxyz | `quatops.numpy.hamilton.wxyz` | `quatops.numpy.jpl.wxyz` |
| NumPy (..., 4), xyzw | `quatops.numpy.hamilton.xyzw` | `quatops.numpy.jpl.xyzw` |

**An xyzw array can use either algebra.** Check the producer's convention
and transform direction. Both QuatOps families apply active right-handed
rotations. In `multiply(a, b)`, the rotation of `b` acts first. Use
`from_xyzw` to load coefficients in the selected algebra. To preserve a
Hamilton rotation when switching to JPL, use the JPL module's
`from_hamilton` with Hamilton **wxyz** input.
See the [convention contract](https://github.com/sheepfling/quatops/blob/main/packages/quatops/docs/API.md#convention-storage-and-rotation)
for passive transforms. For (4, ...) arrays, use `--axis first`.

## Verification and scope

The [JSON catalog](https://raw.githubusercontent.com/sheepfling/quatops/main/packages/quatops/docs/operations.json) links each operation to its
designated test. The [convention tests](https://github.com/sheepfling/quatops/blob/main/packages/quatops/tests/test_convention_products.py)
show how to distinguish a storage change from a change of algebra.

The Python tuple modules have no third-party runtime dependency. NumPy
modules operate on batches without an application-level loop. Both expose
the convention in the import path. We test against independent formulas,
SciPy and `numpy-quaternion`. See the [numerical contracts](https://github.com/sheepfling/quatops/blob/main/packages/quatops/docs/API.md)
for assumptions and limits. Game integrations and experimental frame
converters are outside the supported alpha scope.

## How QuatOps fits

| Tool | Best fit |
| --- | --- |
| QuatOps | Lightweight Python operations, vectorized NumPy batches, explicit Hamilton/JPL behavior, and quaternion algebra alongside rotation tools. |
| [SciPy `Rotation`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.transform.Rotation.html) | A rotation-focused object with conversions among quaternions, matrices, rotation vectors, Euler angles, and other rotation representations. |
| [`numpy-quaternion`](https://quaternion.readthedocs.io/en/latest/) | A quaternion dtype integrated with NumPy arrays and NumPy-style quaternion arithmetic. |

## Install

For a source install from another project, choose one command. Replace
`main` with a reviewed commit SHA to pin the dependency.

```sh
# Python tuples
python -m pip install "quatops @ git+https://github.com/sheepfling/quatops.git@main#subdirectory=packages/quatops"
# Python tuples and NumPy batches
python -m pip install "quatops[numpy] @ git+https://github.com/sheepfling/quatops.git@main#subdirectory=packages/quatops"
```

From the `packages/quatops` directory of a local checkout, use
`python -m pip install .` or `python -m pip install '.[numpy]'` respectively.

## Local CI

From `packages/quatops` or the repository root, run one command with Python 3.9–3.15
(on Windows use `py` in place of `python3`).

```sh
python3 -m scripts.ci
```

The first run creates `.venv` inside the core project and installs
development tools. Later runs reuse it. Look for `PASS` after lint, type
checks, strict catalog verification
and tests. See [checkout and troubleshooting](https://github.com/sheepfling/quatops/blob/main/packages/quatops/docs/contributing/VERIFICATION.md)
for the clone command, individual checks and failure recovery.

To check Numba on **both Python 3.12 and 3.15**, install both interpreters
and run the [two-version check](https://github.com/sheepfling/quatops/blob/main/packages/quatops/docs/contributing/VERIFICATION.md#check-numba-on-python-312-and-315).

```sh
python3 -m scripts.ci numba
```

### Attitude estimation

For a research example of a Hamilton attitude and gyro bias MEKF, see
`packages/quatops-estimation` and `qualification/README.md`
in a full checkout. Both use Python 3.12+. The core install and default CI
remain scoped to QuatOps. Run these checks from the repository root.

```sh
python3.12 -m scripts.ci --package quatops-estimation
python3.12 -m scripts.ci qualification
```

## Documentation and compatibility

The [API contract](https://github.com/sheepfling/quatops/blob/main/packages/quatops/docs/API.md) covers storage rules, available operations,
validation behavior, and numerical limits. The
[documentation map](https://github.com/sheepfling/quatops/blob/main/packages/quatops/docs/README.md) separates user guides from contributor
verification and benchmark tools.

The package retains alternative import paths for compatibility. Use the
canonical paths in the API contract for new code.
