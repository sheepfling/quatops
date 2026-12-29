# Checkout and local CI

The [Python engineering policy](PYTHON_ENGINEERING.md) keeps the alpha
minimum at Python 3.9. The Numba jobs cover a separate pair of interpreters.

Use Git and Python 3.9–3.15 with `venv` and pip. Start with a checkout
of the branch containing the changes you want to check. For an existing
checkout, skip the first two commands. On Windows use `py` for `python3`.

```sh
git clone https://github.com/sheepfling/quatops.git
cd quatops/packages/quatops
python3 -m scripts.ci
```

The first run creates a private `.venv` in `packages/quatops`, installs QuatOps
in editable mode with the `dev` and `typecheck` extras, and runs the checks.
Allow network access for setup and extra time for initial Numba compilation.
No activation is needed. After edits, run **`python3 -m scripts.ci`** again.
A successful run ends with `PASS` and exits zero.

Use `packages/quatops` as the working directory unless specified. The
repository root also forwards `scripts.ci`, `scripts.core_catalog` and
`scripts.behavior_contracts` here. Reports and test paths are package-relative.

## Run routine checks

| Command from the core project directory | What it does |
| --- | --- |
| `python3 -m scripts.ci` | Run all five checks in order |
| `python3 -m scripts.ci lint` | Check source, tests, scripts and experiments with Ruff |
| `python3 -m scripts.ci mypy` | Check the package, checkout scripts and all four typed consumers |
| `python3 -m scripts.ci pyright` | Check the package and apply strict checking to typed consumers |
| `python3 -m scripts.ci coverage` | Verify strict coverage and write JSON and CSV |
| `python3 -m scripts.ci test` | Run the default pytest suite, excluding opt-in benchmarks |
| `python3 -m scripts.ci numba` | Check Numba on Python 3.12 and 3.15 in separate environments |
| `python3 -m scripts.ci setup` | Install or refresh dependencies without running checks |

The [CI workflow](../../../../.github/workflows/ci.yml) uses the same
[check definitions](../../scripts/ci.py) with `--current` to use its
preinstalled environment. The default local run uses one interpreter. GitHub
runs lint, mypy and tests on the Python matrix, strict coverage on 3.12,
3.13 and 3.15, and Pyright on 3.15.

## Check repository Markdown

From the **repository root**, use Python 3.10 or newer. GitHub Actions runs
the same command with Python 3.12.

```sh
python3.12 -m scripts.ci docs
```

The command creates `.venv-docs`, installs the
[pinned tools](../../../../requirements-markdown.txt) and checks Markdown
across the checkout. No activation or global install is needed. Both checks
run even if one fails. Neither edits the source files.

- [mdrepo](../../../../mdrepo.toml) checks path case, links to ignored
  files and reachability from the [root README](../../../../README.md).
  Link new pages from an existing guide and keep targets in the checkout.
- [rumdl](../../../../.rumdl.toml) checks Markdown style, relative links
  and heading fragments. Check command continuations when wrapping lines.

`python3.12 -m scripts.ci all-packages` starts with this check and then
runs the package and qualification suites, including executable examples.
The standalone core suite still runs on Python 3.9.

## Check Numba on Python 3.12 and 3.15

Install both interpreters so `python3.12` and `python3.15` are on your path.
On Windows, the runner uses `py -3.12` and `py -3.15`. From the checkout run

```sh
python3 -m scripts.ci numba
```

The command creates `.venv-numba-3.12` and `.venv-numba-3.15`, installs the
project's development dependencies in each and leaves `.venv` alone. It
reuses the environments on subsequent runs and repeats installation when
`pyproject.toml` changes. To rebuild one environment, move its directory
aside and rerun the command.

For each version, strict coverage checks actual compiled calls and fallback
after injected failures. The Numba tests also exercise optional imports,
registration failures and numerical parity. A skipped required dispatch
case fails verification. Look for the Python, NumPy and Numba versions and
dispatch counts in the terminal. The strict coverage reports are under
`build/numba/3.12/` and `build/numba/3.15/`. The separate Numba tests
report to the terminal. The command stops on the first failure.

For optional warmed timings after verification, run this from a macOS or
Linux shell. It measures 10,000-row Hamilton and JPL multiplication and
rotation in each environment. Run the versions serially on an idle machine.

```sh
for version in 3.12 3.15; do
    .venv-numba-$version/bin/python -m pytest \
        tests/benchmarks/test_public_operations.py \
        -m benchmark -k '10k_quatops and not checked' --benchmark-only \
        --benchmark-json=build/numba/$version/benchmarks.json
done
```

## If a check fails

1. Read the first error above `FAILED`. The runner stops there and prints a
   retry command. After fixing the issue, rerun that check, then the full command.
2. For an interrupted installation, missing tool or changed dependencies,
   run `python3 -m scripts.ci setup`. If you need a different Python version,
   use a fresh checkout and invoke that interpreter on the first run.
3. For a failed behavior case, copy its complete pytest ID, including brackets.
   For example, run the following on macOS or Linux. On Windows use
   `.venv\Scripts\python.exe` for the environment interpreter.

```sh
.venv/bin/python -m pytest -q 'tests/test_dispatch_contracts.py::test_dispatch[quatops.numpy.hamilton.wxyz-rotate.dispatch]'
```

## Verify the quaternion alpha

`python3 -m scripts.ci coverage` checks the catalog, public exports, fresh
imports, behavioral requirements and [independent reference tests](ORACLE_COVERAGE.md).
The terminal shows missing evidence and pass counts. For details, open the
CSV files in a spreadsheet or read the JSON. The files under
`build/core-coverage/` are disposable and describe the last coverage run.

| File | Contents |
| --- | --- |
| `coverage.csv` | One row per operation and module with the primary test ID |
| `behaviors.csv` | One row per required case with convention, layout, route, status and pytest ID |
| `sola.csv` | One row per linked equation group, operation and supported backend |
| `coverage.json` | All three tables, package versions, run time, unreviewed names and exit codes |

For example, filter `coverage.csv` by `status = gap`. The optional `jq`
examples below work from the core project directory.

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

### Check a Solà equation

[sola_equations.csv](../sola_equations.csv) partitions equations 1–229 in
[Solà §§1–4](https://arxiv.org/pdf/1711.02508v1) into inclusive groups.
Lettered parts share the base number. The page is where the group starts.
Filter this source by `candidate` for possible extensions or `context` for
background. Neither receives test credit.

For the reverse lookup, run this without installing NumPy or running tests.

```sh
python3 -m scripts.core_catalog --find to_hamilton --representation numpy \
  --order xyzw --axis first --references
```

- `source`, `url`, `first`, `last`, `section` and `page` locate the published
  equations. `scope` describes the property exercised by QuatOps.
- `derivation` records extra reasoning when a check uses a consequence of the
  printed relation. `quatops_note` records implementation choices or extensions.
  Neither field attributes these additions to the author.
- `nodeid` names the expected test. Check the measured report for pass status.
  An operation with no mapping can still have independent primary tests.

When editing a mapped implementation, cite at least one relevant CSV group
in its docstring, for example `Solà (2017), Eqs. 144–145`. CI compares
each citation with the exact group for that operation on every backend.
A direct alias shares a docstring, but only a measured call under its own
operation name counts toward the report.

The generated `sola.csv` and JSON `sola` rows expand the remaining groups.
Each `identity` row names a dedicated numerical test. A general API test
cannot satisfy it. The verifier requires the exact backend test ID and
an observed successful call in a passing test phase. Multiple links can
share one test. Read `scope` for the property and its limits.

To find the JPL implementations checked against equation 189, run

```sh
jq '.sola[] |
    select((.first|tonumber) <= 189 and (.last|tonumber) >= 189 and
           .convention == "JPL") |
    [.module,.operation,.status]' build/core-coverage/coverage.json
```

### Behavioral verification

[behavior_contracts.json](../behavior_contracts.json) records the reviewed
operations and their required cases. All 89 function names have requirements.
The 1,144 requirements expand to 12,414 cases across applicable scalar and
NumPy modules. Compatibility aliases stay in the primary inventory.

To inspect expected cases before running tests, use the standard library.

```sh
python3 -m scripts.behavior_contracts > /tmp/quatops-behaviors.csv
```

To inspect measured results, filter `behaviors.csv` by `operation = rotate`,
`convention = JPL` and `axis = first`, or query the JSON.

```sh
jq '.behaviors[] |
    select(.operation == "rotate" and .convention == "JPL" and
           .axis == "first")' build/core-coverage/coverage.json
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

Local release checks and the CI coverage jobs use
`--require-complete` to reject unreviewed names as well. The default
command still lists unreviewed names for exploratory work.
The numerical limitation for
[issue 6](https://github.com/sheepfling/quatops/issues/6) remains visible
alongside results and earns no passing case.

To extend coverage, audit the existing assertions, add reviewed requirements
and enumerate the expected variants independently in tests. The original
`requirements` entries use `test_function[module-variant]` IDs. For a
shared check, add a variant to `groups` with an explicit list of operations.
Each applicable module gets a separate `test_function[module-operation.variant]`
ID. Prefix a group key with the family name to reuse a variant across
suites. For example, `algebra.overflow` expands to `norm.overflow` and other
operation-specific IDs. Duplicate requirements fail expansion. The family suites
compare expanded IDs against independent parameter lists. Dispatch checks
also compare the inventory against canonical NumPy pairs and the core kernel
set. Keep checks in test helpers and verification tooling. Never load
the registry in a runtime backend.

### Query acceleration by operation and layout

In `behaviors.csv`, filter by `operation = conjugate` and `batch_size = 128`.
Compare the `route` and `order` columns for `wxyz` and `xyzw`.
The `kernels` field lists expected dispatcher names separated by spaces.
A passing dispatch case confirms the calls actually occurred.

```sh
jq '.behaviors[] |
    select(.variant == "dispatch" and .operation == "conjugate") |
    {module, batch_size, route, kernels, status}' build/core-coverage/coverage.json
jq '.behaviors[] |
    select(.batch_size != "" and .route == "fallback" and
           .status != "passed")' build/core-coverage/coverage.json
```

The registry's `dispatch` section defines one packed workload per canonical
NumPy pair, plus integer powers and parallel distances. Batch size counts
outer rows. Each estimator row contains two quaternions or three vector
correspondences. The [dispatch tests](../../tests/test_dispatch_contracts.py)
observe calls at the declared size and one row below. For parallel distance
checks, the smaller batch uses the serial kernel. At the declared size,
the tests compare results, shapes and dtypes with dispatch disabled.

- `numba` requires successful kernel calls with compiled signatures.
- `numpy` with a batch size requires zero kernel calls on that workload.
- `fallback` injects execution failures, checks every attempted kernel,
  then retries to verify eviction. The registry's `on_failure` names extra
  kernels attempted after an earlier failure.

These rows describe the selected inputs. Contiguity, broadcasting, optional
arguments and other batch sizes can change the route. A blank batch size
identifies a separate family or pilot case. Mathematical references remain
independent of the dispatch comparisons.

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

## Release checks

1. Run `python3 -m scripts.ci` and `python3 -m scripts.ci numba` in a clean
   checkout. Check hosted results separately for the same revision. Review
   any skipped tests, numerical limits and exclusions. Require zero
   unreviewed operations and no gaps in the required cases.
2. Check [Numba dispatch](#query-acceleration-by-operation-and-layout) on
   both sides of size thresholds, including unavailable and failing kernels.
   [Compare hot paths](#compare-hot-paths-across-revisions) on the same
   machine against a recorded baseline.
3. Build the source archive and wheel with `python3 -m build` in an
   environment with the build frontend. Install the wheel in a fresh
   environment outside the checkout. Verify scalar imports before adding
   NumPy, then exercise both vectorized conventions.
4. Check that the wheel excludes verification tooling. The source archive
   must contain the catalogs, tests and verifier. From its unpacked root
   run `python -m scripts.verify_core --require-complete` with the development
   dependencies installed. The Solà CSV is required for the offline evidence
   check. The source archive includes the original QuatOps companion.
   Private sources and generated reports stay outside both packages.

## Compare hot paths across revisions

Run from the core project directory with Git, tar and the development environment.
Use committed revisions. The command ignores working tree changes.

```sh
mkdir -p build/benchmarks
.venv/bin/python -m scripts.benchmark_core --base e6bc2b1 --candidate HEAD \
    --rounds 5 > build/benchmarks/alpha.json
```

The script alternates revision order and runs each sample in a fresh process
with its own Numba cache. It times Hamilton scalar import, incremental NumPy
backend import, and the first compiled 128-row rotation separately. The
first compiled call includes lazy loading. Filesystem caches may be warm.
Warmed measurements use five repetitions of 5,000 scalar calls or 300
NumPy calls on packed float64 `wxyz` rows. Each process reports its median.
The JSON includes raw process measurements and min, median and max in
nanoseconds per call. Review the spread before drawing conclusions about
small differences. This comparison sets no timing threshold.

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
