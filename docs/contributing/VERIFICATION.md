# Contributor verification

This page is for development checks. Package users can use the
[README](../../README.md) and [API contract](../API.md) without installing the
development tools.

## Set up the development environment

From the repository root, create the local environment and install the declared
development dependencies:

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev,typecheck]'
```

Use the repository `.venv` for all Python commands. Do not substitute a global
interpreter when a dependency is missing.

## Verify the quaternion alpha

From the repository root, run the focused check after installing the
development dependencies.

```sh
.venv/bin/python -m scripts.verify_core
```

This compares the [JSON catalog](../operations.json) with the
[operation guide](../operations.md) and scalar and NumPy exports,
checks first imports in separate processes and runs the behavioral checks,
edge contracts and seven mathematical
[oracle suites](ORACLE_COVERAGE.md#coverage-map-and-branch-policies).
Open `build/core-coverage/index.html` locally. The standalone report includes
the run time, interpreter and pytest exit code. Choose **Path → canonical**
to exclude scalar compatibility imports. Select **Operation → rotate**,
**Mode → vectorized** and **Convention → JPL** to inspect four layouts.
Expand the reference for the exact pytest ID. Select **Status → gap** to
isolate missing evidence. Export the selection or query the complete
`build/core-coverage/coverage.json` directly, for example with jq.

```sh
jq '.rows[] | select(.status == "gap" or .limit != "")' build/core-coverage/coverage.json
```

A pair needs a successful call in the designated primary test and a passing
test call phase. The script exits nonzero for missing pairs or pytest errors.
Other successful calls, including setup helpers, appear separately.
Check the overall exit code even if every primary row passes. The matrix
counts operation names, including synonyms. NumPy compatibility paths are
checked for identity separately. Vectorized denotes the NumPy interface,
without implying a particular kernel, speed or exhaustive input coverage.
Behavioral cases have their own counts, separate from primary pairs.

### Behavioral verification

[behavior_contracts.json](../behavior_contracts.json) records the reviewed
operations and their required cases. The analytic, algebra and conversion
families cover 64 function names with 676 requirements and 7,636 cases
across the applicable scalar and NumPy modules. Compatibility aliases stay in the primary inventory.
The [coverage plan](ALPHA_COVERAGE_PLAN.md) tracks the remaining families.

Export expectations with the standard library, then measure the actual cases
with the development environment.

```sh
.venv/bin/python -S -m scripts.behavior_contracts > /tmp/quatops-behaviors.csv
.venv/bin/python -m scripts.verify_core
```

In the report, select **Behavioral requirements**, **rotate**, **JPL** and **first**.
The two coefficient orders have 19 cases each. For scripts, use
`build/core-coverage/behaviors.csv` or query the JSON.

```sh
jq '.behaviors[] | select(.operation == "rotate" and .convention == "JPL" and .axis == "first")' build/core-coverage/coverage.json
jq '{unreviewed, verification_exit, pytest_exit, dependencies}' build/core-coverage/coverage.json
```

A requirement ID combines the operation and variant. Its mode selects
canonical backends. Each expanded row gives the expected behavior, route,
contract and exact pytest ID. The test helper records the actual module and
requirement after checking results or the expected exception. A case must
finish setup, call and teardown successfully with matching evidence. A
skipped, failed or missing case makes the verifier exit nonzero, even when
pytest alone would pass. Without Numba the compiled cases are skipped and
reported separately. An unavailable accelerator cannot earn compiled credit.

During migration the default command enforces reviewed requirements and
lists unreviewed names. Run `.venv/bin/python -m scripts.verify_core --require-complete`
to fail on any unreviewed names as well. This stricter check is expected to
fail until every operation is reviewed. The numerical limitation for
[issue 6](https://github.com/sheepfling/quatops/issues/6) remains visible
alongside results and earns no passing case.

To extend coverage, audit the existing assertions, add reviewed requirements
and enumerate the expected variants independently in tests. The original
`requirements` entries use `test_function[module-variant]` IDs. For a
shared check, add a variant to `groups` with an explicit list of operations.
Each applicable module gets a separate `test_function[module-operation.variant]`
ID. Prefix a group key with the family name to reuse a variant across
suites. For example, `algebra.overflow` expands to `norm.overflow` and other
operation-specific IDs. Duplicate requirements fail expansion. Each suite
compares its expanded IDs against an independently defined parameter list. Keep checks in test helpers and
verification tooling. Never load the registry in a runtime backend.

### Catalog format and maintenance

`docs/operations.json` is the reviewed inventory. Schema version 1 has two
objects keyed by public function name and module import path respectively.

- `operations` gives the category, task, result rule, supported conventions,
  reference method, known limit and expected pytest `file::function`.
- `backends` gives the convention, scalar or vectorized mode, representation,
  coefficient order, component axis and canonical or alias status.
- Each operation applies to every backend in its listed conventions.
  The pair of operation and module identifies a row. Use
  `python -m scripts.core_catalog > catalog.csv` to expand these rows offline.
  This command imports neither QuatOps nor third-party libraries.

The inventory contains no run results. The verifier adds `status`, the
parameterized `primary` test ID and `other_calls` to each measured row.
In `coverage.csv`, the last field is a JSON array. In `coverage.json`,
the top-level metadata records run time, Python version and pytest exit code.

When adding an operation, update the JSON entry, operation guide, API
contract, public modules and independent oracle together. Ordinary pytest
checks the inventory and exports. The focused command also requires actual
calls in the designated passing tests. Both run in CI.

## Run routine checks

These are the same checks used by CI:

```sh
.venv/bin/python -m scripts.verify_core
.venv/bin/python -m pytest -q
.venv/bin/python -m mypy tests/typing_tests/foundational_consumer.py \
    tests/typing_tests/consumer.py tests/typing_tests/float32_consumer.py
.venv/bin/pyright --pythonpath .venv/bin/python
.venv/bin/ruff check src tests experiments
```

Pytest's default configuration skips opt-in performance cases. The routine
suite covers API behavior, conventions, numerical edge cases, scalar and NumPy
surfaces, and independent SciPy and numpy-quaternion references. The detailed
test map is in [oracle coverage](ORACLE_COVERAGE.md).

CI runs the declared Python compatibility matrix. Check the workflow results
for the current branch when confirming a change; this page intentionally does
not preserve old pass counts or environment snapshots.

## Run opt-in benchmarks

Install the declared development dependencies, then run the benchmark suite:

```sh
.venv/bin/python -m pytest tests/benchmarks -m benchmark --benchmark-only \
    --benchmark-group-by=group --benchmark-columns=median \
    --benchmark-json=/tmp/quatops-benchmarks.json
```

The benchmark cases check correctness before timing and warm optional Numba
kernels where applicable. Results describe only the machine and software
versions used for that run. Keep raw output with the run artifact; do not treat
timings or winner rankings in a checked-in document as durable performance
claims. See [the experiment guide](../../experiments/README.md) for narrower
commands.

## Inspect optional Numba coverage

Numba is an optional accelerator. To inspect the public API route catalog and
the signatures actually compiled in the current environment, run:

```sh
.venv/bin/python experiments/numba_coverage.py
```

The report distinguishes direct Numba paths, compositions that reuse compiled
kernels, and ordinary NumPy vectorization. The compatibility tests also check
that registered dispatchers compile when Numba is installed. Correctness tests
remain runnable without Numba through the NumPy fallbacks.
