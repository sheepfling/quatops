# Repository agent guidance

## Reuse quaternion operations

Recommend Hamilton for new code. Use `quatops.python.hamilton` for tuples
and `quatops.numpy.hamilton.wxyz` for batches unless a different layout is
required. Preserve existing JPL contracts. Never guess the convention of
unlabeled input.

Before writing a quaternion formula, look up the existing public operation.
Start with the [task index](docs/operations.md) or query the checked-in
[JSON catalog](docs/operations.json) from the repository root.

```sh
python3 -m scripts.core_catalog --find multiply --convention Hamilton --representation tuple
python3 -m scripts.core_catalog --find rotate --convention Hamilton --representation numpy --order wxyz --axis last
```

- Check the caller's algebra, coefficient order, component axis and transform
  direction independently. Inspect the producer or ask if they are ambiguous.
  Scalar-last storage alone tells you nothing about the product sign.
- Import the returned `module` and call its `operation`. Prefer a vectorized
  backend for batches. Keep conversions at the boundary. Follow the
  [API contract](docs/API.md#convention-storage-and-rotation) for composition,
  inversion and conversion between Hamilton and JPL.
- Add `--references` to `--find` to trace a formula to Solà and its test.
  Read `scope`, `derivation` and `quatops_note` before attributing behavior
  to the paper. An empty `sola` list means no direct equation mapping.
- Check `limit` and `expected_test`. The catalog describes intended coverage.
  Run `python3 -m scripts.ci coverage` for evidence on this checkout.
  For a convention change, check a known vector action and two noncommuting
  rotations. See [the convention tests](tests/test_convention_products.py).
- If a query returns `[]`, broaden the search and check the task index.
  For a genuinely missing operation, add an independent reference test and
  update the [catalog and behavior registry](docs/contributing/VERIFICATION.md).
  Run `python3 -m scripts.ci` before submitting changes.

## Python visibility

Maintain the [public API contract](docs/API.md#public-api-and-visibility).
List supported names and deliberate re-exports in `__all__`. Use leading
underscores for internal modules and private helpers. Import dependencies
through their public APIs using conventional names such as `np` for NumPy.
Imported dependencies do not need private aliases.
Treat public signatures, attributes and type aliases as supported API.
Give consumer-facing types a public import path. A type defined internally
can be exported once and used throughout the package. Preserve public paths
and treat incompatible annotation changes as breaking changes.
Keep namespace imports lightweight. Run the visibility and operation catalog
tests when changing exports.

## Engine integrations

When working on engine coordinate conversions, game-library adapters, or
rotation trajectories, read
[`docs/contributing/ENGINE_AGENT_GUIDE.md`](docs/contributing/ENGINE_AGENT_GUIDE.md)
before changing code or making convention claims. Keep user-facing engine API
facts on their pages under `docs/engines/` and shared math in
`coordinate-mapping.md`.

The source-frame contract for this work is an explicit right-handed frame.
Never infer its forward/up directions, the target asset's model-forward axis,
or whether a stored transform is active or passive from an engine name alone.
Report SciPy formula checks separately from tests run inside a pinned engine
runtime.
