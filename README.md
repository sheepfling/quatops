# QuatOps

Tested Hamilton and JPL quaternion operations for Python tuples and NumPy
batches. **QuatOps is the package for application use.** The estimator and
flight simulations exercise the quaternion math under noisy, coupled motion.

| Project | Python | Start here |
|---|---|---|
| [quatops](packages/quatops/README.md) | 3.9+ | [Choose an operation](packages/quatops/docs/operations.md) for rotations, composition, interpolation and Jacobians |
| [quatops-estimation](packages/quatops-estimation/README.md) (research) | 3.12+ | [Choose a filter](packages/quatops-estimation/README.md#choose-an-entry-point) for attitude, inertial navigation, custom states or an IMM |
| [Qualification](qualification/README.md) | 3.12+ | [Replay IMU, GPS and star-tracker data](qualification/README.md#paired-sensor-replay) and check consistency |

[Swap a vehicle, sensor suite or estimator](qualification/experiments.md) in the research checkout.
The [road turn](qualification/experiments.md#compare-imm-banks-on-one-drive)
takes a few seconds and shows how to change an IMM bank without changing the
observations.

## Quick start

Run from the repository root in a virtual environment. Choose one install.

```sh
# Scalar operations
python -m pip install ./packages/quatops
# Scalar and vectorized operations
python -m pip install './packages/quatops[numpy]'
# Local estimation research and core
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
python3 -m scripts.core_catalog --find rotate --convention Hamilton \
  --representation numpy --order wxyz --axis last
```

See the [core documentation](packages/quatops/docs/README.md),
[agent guide](llms.txt) and [Solà and JPL notes](packages/quatops/references/README.md).

## Local CI

Run from the repository root. See the [contributor instructions](AGENTS.md)
and [verification guide](packages/quatops/docs/contributing/VERIFICATION.md).

| Task | Command |
|---|---|
| Check core QuatOps | `python3 -m scripts.ci` |
| Check all Markdown with mdrepo and rumdl | `python3.12 -m scripts.ci docs` |
| Check estimator code, tests and examples | `python3.12 -m scripts.ci --package quatops-estimation quick` |
| [Preview a Shuttle launch and gliding return](qualification/shuttle.md) | `.venv-qualification/bin/python -m qualification.shuttle_report artifacts/shuttle/preview --preview` |
| [Fly a one-orbit IMU and IMM replay](qualification/README.md#friendship-7-imu-and-imm-comparison) | `.venv-qualification/bin/python -m qualification.friendship_bank` |
| [Trace one GPS spike](qualification/README.md#debug-one-trial) | `python3.12 -m scripts.ci fusion --scenario fault --method imm --trial 7 --table` |
| Check both wheels in isolation before submission | `python3.12 -m scripts.ci --package quatops-estimation` |
| Refresh the editable environment and check studies | `python3.12 -m scripts.ci qualification` |
| Repeat simulation checks | `python3.12 -m scripts.ci qualification quick` |
| Check Markdown, both packages and qualification | `python3.12 -m scripts.ci all-packages` |

The [Markdown check](packages/quatops/docs/contributing/VERIFICATION.md#check-repository-markdown)
runs the same command locally and in GitHub Actions. It sets up `.venv-docs`
automatically. The default core command stays independent of these tools.

Each package has a local `.venv` for development. Only `.venv-qualification`
installs the IMU simulator. The quick commands reuse their environments. See [qualification](qualification/README.md)
for individual test commands and reproducible Monte Carlo comparisons.

## Updating an existing checkout

Replace `pip install .` with `pip install ./packages/quatops`. Reinstall editable
dependencies with `python -m pip install -e ./packages/quatops`. For Git URLs,
append `#subdirectory=packages/quatops` after the revision. See the
[install examples](packages/quatops/README.md#install). Python imports are unchanged.

## Releases

Only `quatops` targets PyPI. See the [core release guide](RELEASE.md).
