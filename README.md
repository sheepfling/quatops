# QuatOps

QuatOps provides **tested Hamilton and JPL quaternion operations** for
Python tuples and NumPy batches. Choose the algebra and layout at import
time, then reuse the library for composition, vector rotation, interpolation,
conversions and attitude estimation.

A quaternion product fits in a few lines. A sign error can pass identity
tests and still reverse the order of two rotations. Before writing a new
formula by hand or asking an AI assistant to generate one, look up the
tested operation and check its convention.

## Use QuatOps in another project

The [short guide for coding assistants](https://github.com/sheepfling/quatops/blob/main/llms.txt)
includes a reusable `AGENTS.md` instruction and a known rotation to test.
After installation, search the installed API from your project's environment.

```sh
python -m pydoc quatops
python -m pydoc quatops.python.hamilton.rotate
python -m pydoc quatops.numpy.jpl.xyzw
```

The last command requires the NumPy extra. The links below track the
[repository](https://github.com/sheepfling/quatops) on `main`. Check the
installed version when working with a pinned dependency.

## Find the right operation

Start with the [task index](https://github.com/sheepfling/quatops/blob/main/docs/operations.md) or search from a checkout
with standard Python. These queries work before installation.

```sh
python3 -m scripts.core_catalog --find rotate --convention Hamilton --representation tuple
python3 -m scripts.core_catalog --find interpolate --convention JPL --representation numpy --order xyzw --axis last
```

An exact function name takes priority over a text search. Each JSON result
gives the canonical module to import, function name, layout, rule,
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
See the [convention contract](https://github.com/sheepfling/quatops/blob/main/docs/API.md#convention-storage-and-rotation)
for passive transforms. For (4, ...) arrays, use `--axis first`.

## Verification and scope

The [JSON catalog](https://raw.githubusercontent.com/sheepfling/quatops/main/docs/operations.json) links each operation to its
designated test. The [convention tests](https://github.com/sheepfling/quatops/blob/main/tests/test_convention_products.py)
show how to distinguish a storage change from a change of algebra.

The Python tuple modules have no third-party runtime dependency. NumPy
modules operate on batches without an application-level loop. Both expose
the convention in the import path. We test against independent formulas,
SciPy and `numpy-quaternion`. See the [numerical contracts](https://github.com/sheepfling/quatops/blob/main/docs/API.md)
for assumptions and limits. Game integrations and experimental frame
converters are outside the supported alpha scope.

## Quick start

For individual operations, use the plain Python tuple backend:

```python
from math import pi

from quatops.python import hamilton

q = hamilton.from_axis_angle((0, 0, 1, pi / 2))
rotated = hamilton.rotate(q, (1, 0, 0))
# Approximately (0, 1, 0).
```

For NumPy operations, select the convention and coefficient order explicitly:

```python
from math import pi

from quatops.numpy.jpl import xyzw as jpl_xyzw

q = jpl_xyzw.from_rotvec([(0, 0, 0), (0, 0, pi / 2)])
rotated = jpl_xyzw.rotate(q, (1, 0, 0))
# Shape (2, 3). The rows are approximately (1, 0, 0) and (0, 1, 0).
```

The NumPy modules also provide vectorized operations over arrays and batches.

## How QuatOps fits

QuatOps covers general quaternion algebra alongside rotation operations.
Choose based on the workload, conventions, and value representation your code
needs.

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
python -m pip install "quatops @ git+https://github.com/sheepfling/quatops.git@main"
# Python tuples and NumPy batches
python -m pip install "quatops[numpy] @ git+https://github.com/sheepfling/quatops.git@main"
```

From a local QuatOps checkout, use `python -m pip install .` or
`python -m pip install '.[numpy]'` respectively.

## Local CI

From the root of a Git checkout, run one command with Python 3.9–3.15
(on Windows use `py` in place of `python3`).

```sh
python3 -m scripts.ci
```

The first run creates `.venv` and installs development tools. Later runs
reuse it. Look for `PASS` after lint, type checks, strict catalog verification
and tests. See [checkout and troubleshooting](https://github.com/sheepfling/quatops/blob/main/docs/contributing/VERIFICATION.md)
for the clone command, individual checks and failure recovery.

To check Numba on **both Python 3.12 and 3.15**, install both interpreters
and run the [two-version check](https://github.com/sheepfling/quatops/blob/main/docs/contributing/VERIFICATION.md#check-numba-on-python-312-and-315).

```sh
python3 -m scripts.ci numba
```

## Documentation and compatibility

The [API contract](https://github.com/sheepfling/quatops/blob/main/docs/API.md) covers storage rules, available operations,
validation behavior, and numerical limits. The
[documentation map](https://github.com/sheepfling/quatops/blob/main/docs/README.md) separates user guides from contributor
verification and benchmark tools.

The package retains alternative import paths for compatibility. Use the
canonical paths in the API contract for new code.
