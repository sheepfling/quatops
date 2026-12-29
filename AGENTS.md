# Repository agent guidance

## Before editing Python

Read the [Python engineering policy](packages/quatops/docs/contributing/PYTHON_ENGINEERING.md)
before changing source, tests, tooling, typing or public documentation.
**Keep Python 3.9 for core QuatOps and the shared CLI.** This is an intentional
project decision. Do not raise it for modernization or ask again during
routine work. Python 3.12 and 3.15 are the dedicated Numba jobs.
The main matrix is 3.9–3.15.

Follow the [import architecture](packages/quatops/docs/contributing/PYTHON_ENGINEERING.md#architecture-and-imports).
Keep first-party dependencies acyclic. Import at module scope and document
any operational exception. Never use a late import or a typing guard to
hide a cycle. Run `packages/quatops/tests/test_import_architecture.py`
after import changes.

Apply the [record and copying rules](packages/quatops/docs/contributing/PYTHON_ENGINEERING.md#named-records-collections-and-copying)
to nested data, test fixtures and scripts as well as return values. Name distinct
roles. Preserve the mathematical tuple layouts and public unpacking contracts.
Reuse stable immutable values. Explain any copy by the ownership, snapshot,
normalization or interoperability requirement it serves.

## Choose the package

- Run `python3.12 -m scripts.ci docs` from the root for Markdown changes.
  Link new pages from a reachable guide. Run the owning project's tests
  for executable examples. See the [Markdown checks](packages/quatops/docs/contributing/VERIFICATION.md#check-repository-markdown).
- Keep quaternion operations in [QuatOps](packages/quatops/README.md) (Python 3.9+).
  Run `python3 -m scripts.ci --package quatops` or the equivalent default.
- Keep research filters in [quatops-estimation](packages/quatops-estimation/README.md)
  (Python 3.12+). Use the [estimator guide](packages/quatops-estimation/llms.txt)
  and [catalog](packages/quatops-estimation/docs/catalog.json). Keep the
  estimator local to the research workflow. Only core targets PyPI.
  Verify both wheels with
  `python3.12 -m scripts.ci --package quatops-estimation`.
- Keep `imu-error-model` external and test-only. Run
  `python3.12 -m scripts.ci qualification` for [sensor studies](qualification/README.md).
  Neither distribution imports qualification code.
- For [vehicle experiments](qualification/experiments.md), separate truth,
  simulated sensors, filter assumptions and scoring. Reuse
  `Experiment.observations` and `qualification.imm_replay.replay` to compare
  banks on paired readings. Keep phase labels and reference states out of
  estimator callbacks. Friendship 7 gates belong to its preset. Use the
  [Shuttle study](qualification/shuttle.md) for parallel propulsion,
  lifting entry and fixed-runway scoring. Keep offline fitting explicit.

## Reuse quaternion operations

Recommend Hamilton for new code. Use `quatops.python.hamilton` for tuples
and `quatops.numpy.hamilton.wxyz` for batches unless a different layout is
required. Preserve existing JPL contracts. Never guess the convention of
unlabeled input.

Before writing a quaternion formula, look up the existing public operation.
Start with the [task index](packages/quatops/docs/operations.md) or query the checked-in
[JSON catalog](packages/quatops/docs/operations.json) from the repository root.

```sh
python3 -m scripts.core_catalog --find "compose rotations" \
  --convention Hamilton --representation tuple
python3 -m scripts.core_catalog --find rotate --convention Hamilton \
  --representation numpy --order wxyz --axis last
```

- Check the caller's algebra, coefficient order, component axis and transform
  direction independently. Inspect the producer or ask if they are ambiguous.
  Scalar-last storage alone tells you nothing about the product sign.
- Import the returned `module` and call its `operation`. Prefer a vectorized
  backend for batches. Keep conversions at the boundary. Follow the
  [API contract](packages/quatops/docs/API.md#convention-storage-and-rotation) for composition,
  inversion and conversion between Hamilton and JPL.
- Add `--references` to `--find` to trace a formula to Solà and its test.
  Read `scope`, `derivation` and `quatops_note` before attributing behavior
  to the paper. An empty `sola` list means no direct equation mapping.
- Check `limit` and `expected_test`. The catalog describes intended coverage.
  Run `python3 -m scripts.ci coverage` for evidence on this checkout.
  For a convention change, check a known vector action and two noncommuting
  rotations. See [the convention tests](packages/quatops/tests/test_convention_products.py).
- Search by exact name or task. Treat result order as guidance for new code.
  If a query returns `[]`, check the task index and the selected filters.
  Keep known convention and layout constraints when choosing an operation.
  For a genuinely missing operation, add an independent reference test and
  update the [catalog and behavior registry](packages/quatops/docs/contributing/VERIFICATION.md).
  Run `python3 -m scripts.ci` before submitting changes.

## Python API review

- Put one explicit, sorted, literal `__all__` immediately after imports.
  Prefer [direct imports](packages/quatops/docs/contributing/PYTHON_ENGINEERING.md#import-style-and-symbol-references)
  for unambiguous symbols and types. Keep qualification where it distinguishes
  conventions, layouts or backends. Preserve conventional names like `np`.
  Avoid wildcard imports and private aliases for visibility. Let Ruff sort imports.
- Preserve the [public API contract](packages/quatops/docs/API.md#public-api-and-visibility),
  including import paths, annotated attributes, aliases, errors and defaults.
  Trace each [domain type to its owner](packages/quatops/docs/contributing/PYTHON_ENGINEERING.md#public-api-integrity-and-type-ownership).
  Relocate or intentionally re-export the original type if callers lack a
  supported path. Never create a substitute to work around visibility.
- Fully annotate code and document public behavior. Ensure public hints
  resolve on Python 3.9. Keep runtime and static signatures consistent.
  Check each docstring against the backend algebra and coefficient order,
  especially when adapting an example or copying an operation.
- Check scalar and batched calls, optional dependencies and package imports.
  Run `python3 -m scripts.ci` before submitting. Record new exceptions in
  the policy with the reason and a condition for revisiting them.

## Engine integrations

When working on engine coordinate conversions, game-library adapters, or
rotation trajectories, read
[`packages/quatops/docs/contributing/ENGINE_AGENT_GUIDE.md`](packages/quatops/docs/contributing/ENGINE_AGENT_GUIDE.md)
before changing code or making convention claims. Keep user-facing engine API
facts on their pages under `packages/quatops/docs/engines/` and shared math in
`coordinate-mapping.md`.

The source-frame contract for this work is an explicit right-handed frame.
Never infer its forward/up directions, the target asset's model-forward axis,
or whether a stored transform is active or passive from an engine name alone.
Report SciPy formula checks separately from tests run inside a pinned engine
runtime.
