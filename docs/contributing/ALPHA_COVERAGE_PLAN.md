# Quaternion alpha coverage plan

**Status — all 89 cataloged names reviewed for their declared cases.** The
[behavioral registry](../behavior_contracts.json) covers 1,144 requirements
across 12,414 canonical cases. See [verification](VERIFICATION.md#behavioral-verification)
for the local commands and evidence rules. Step 4 now includes a dispatch audit
and a reproducible hot-path comparison. The [Solà checks](VERIFICATION.md#check-a-solà-equation)
cover 55 groups across 34 operations. Release qualification remains open
until the candidate passes package and hosted checks and receives review.

The alpha covers the scalar and NumPy API in the [operation catalog](../operations.json).
Game integrations and experimental converters stay outside this review.
Completion means every declared requirement has evidence for every applicable
case. It makes no claim about every possible floating-point input.

## Baseline and counting

| Inventory | Scope |
| --- | --- |
| 89 function names | 87 shared and two JPL conversions, including synonyms |
| 528 canonical scalar pairs | Tuple, NamedTuple and frozen dataclass for both conventions |
| 704 canonical NumPy pairs | Both conventions, both coefficient orders and both component axes |
| 789 scalar alias pairs | Compatibility checks reported separately |
| Eight additional NumPy import aliases | Export identity checked separately |

The current [verifier](../../scripts/verify_core.py) observes successful
calls in designated passing tests. One such call cannot establish every
branch of an operation. For example, the ordinary SLERP check can pass
when the long-arc check disappears. The existing [oracle map](ORACLE_COVERAGE.md)
is the starting point for locating assertions.

Track two independent questions throughout the rollout.

1. **Inventory completeness.** Which of the 89 names have had their
   documented behavior reviewed and their requirements enumerated?
2. **Evidence completeness.** Of the applicable cases for reviewed names,
   which passed on this run? Report missing, failed and skipped cases
   separately. Always show the unreviewed names alongside the result.

## Work sequence

| Order | Deliverable | Acceptance check |
| --- | --- | --- |
| 0 | Preserve the existing baseline | A clean checkout contains the JSON, guide, scripts, tests, workflow and manifest. The CSV expands offline and the focused suite reproduces the expected pairs without prior build output. |
| 1 | Define the registry and pilot it with `rotate` | Enumerate the pilot cases below. Removing, skipping or misassigning one required test fails local verification and names the missing case. |
| 2 | Audit each family against existing tests | Every operation has a review disposition. Record missing tests separately from existing tests that need an evidence mapping. |
| 3 | Fill verified gaps family by family | Each reviewed family meets its required cases on all applicable canonical backends. Test the compatibility imports separately. |
| 4 | Verify acceleration, fallback and performance | Record actual execution routes, compare results and benchmark representative workloads. Keep timing evidence separate from mathematical pass counts. |
| 5 | Validate the distribution | Repeat the release checks below from a clean checkout and the built package. Record any unresolved scope decisions before tagging. |

Steps 2 and 3 can alternate by family after the pilot. Start route verification
with the pilot and extend it as families become ready.

## Registry and local CI

Keep `docs/operations.json` as the source for supported functions, modules,
conventions and primary references. Add a versioned `docs/behavior_contracts.json`
for requirements and evidence mappings. Reuse named requirements for shared
behavior. Expand the applicable cases in tooling so no one has to maintain
thousands of nearly identical rows.

| Durable field | Example or purpose |
| --- | --- |
| Requirement ID and operation | `rotate.zero_quaternion`, `rotate` |
| Expected behavior and contract link | Raise `ValueError` for a zero quaternion, linked to the API section |
| Applicability | Canonical modules, restricted by mode, convention, layout or route where necessary |
| Variant | Named case such as body frame, world frame or long arc |
| Evidence | Test file, function, stable case ID and reference method |
| Disposition | Required, inapplicable with a reason, or documented limitation with scope and issue |

Use the requirement ID, module, variant and route as the measured case key.
Include the interpreter and dependency versions in run metadata. Keep time,
pass status, counts, CSV and JSON in generated output. Catalog export must
work with the standard library alone. No runtime registration, decorators,
imports of verification tools or per-call coverage branches.

- Ordinary pytest validates unique IDs, references, supported selectors,
  nonempty expansions, signature and documentation drift, and exact matches
  between expected and collected cases. Flag a removed requirement in review
  even when the remaining cases are green.
- Run `python3 -m scripts.ci` for local CI. Its coverage step includes the
  primary checks, edge contracts, behavioral cases and dispatch audit.
- Bind evidence to the exact parameterized case and its assertion. Split
  broad tests or add test-only assertion helpers where attribution is
  ambiguous. A setup call, successful return, wrong backend, expected failure
  or skipped test cannot satisfy a required case. Expected exceptions count
  through passing rejection assertions. Fail the run on collection or
  teardown errors.
- Use `python3 -m scripts.ci coverage` for the strict coverage step alone.
  Release verification must fail on any unreviewed name, missing required
  case or unavailable required environment. A local run without Numba can
  verify fallback behavior and must identify compiled checks as unrun.
- Add negative tests for a dropped backend, duplicate ID, empty selector,
  stale test reference, wrong parameter, missing assertion and skipped case.
  Delete generated reports and repeat to prove the checks are independent of
  previous results.

## First implementation slice — rotate

Start with six canonical scalar modules and eight canonical NumPy modules.
Expand only applicable variants. Audit the listed sources before adding tests.

| Requirement | First evidence to inspect |
| --- | --- |
| Active rotation, non-unit scaling, sign invariance and equivalent Hamilton/JPL inputs | [Independent rotation oracle](../../tests/test_numpy_quaternion_oracle.py) and convention tests |
| Zero quaternion, nonfinite coefficients, malformed vector and invalid dtype | [Edge contracts](../../tests/test_oracle_edge_contracts.py) and [NumPy dtype tests](../../tests/test_numpy_dtype.py) |
| Broadcast, empty and multidimensional batches, component position and scalar parity | [Component axes](../../tests/test_numpy_component_axes.py) and [rotation precision](../../tests/test_rotation_precision.py) |
| Pure NumPy, compiled dispatch and fallback after failures | [Fallback checks](../../tests/test_numpy_rotate_fallback.py) and [Numba tests](../../tests/test_numba_compatibility.py) |
| Extreme cancellation and underflow | [Numerical limits](../API.md#conventions-and-errors) and [issue 6](https://github.com/sheepfling/quatops/issues/6) |

Keep supported finite-range regressions required. Track the lack of a general
componentwise accuracy guarantee separately. Keep high-precision comparisons
in research tooling. Do not add precision dispatch to the default hot path.

The pilot is ready when a query for JPL component-first NumPy `rotate`
shows both coefficient orders, each required case, its test ID and outcome,
and the limitation separately. Prove that dropping the zero-input assertion
is detected while the ordinary rotation oracle still passes.

## Conversion review

The [conversion tests](../../tests/test_conversion_contracts.py)
cover 22 additional functions through 2,306 cases. They use fixed physical
rotations, explicit coefficient layouts and expected errors. The existing
[rotation oracle](../../tests/test_rotation_conversion_oracle.py)
retains randomized references and all 24 Euler sequences.

- Check coefficient permutations and Hamilton/JPL signs on non-unit and
  zero inputs. The two Hamilton conversion helpers apply only to JPL modules.
- Check identity, exact half turns, nonprincipal MRPs and swing/twist
  degeneracy. Exercise proper rotation validation, tolerance bounds,
  translation and the homogeneous bottom row.
- Check degree output and gimbal tolerance, mixed-case rejection, independent
  angle and coefficient axes, and status-mask shape.
- For each NumPy layout, check read-only multidimensional and empty inputs,
  output shape and dtype, complex rejection and one bad sample in a batch.

The rotate pilot distinguishes compiled dispatch and fallback. The
analytic suite also checks the compiled threshold for selected branches.
The [dispatch audit](VERIFICATION.md#query-acceleration-by-operation-and-layout)
adds 179 requirements and 1,398 cases. The default workloads cover 704
canonical NumPy pairs. Of these, 630 call compiled kernels and 74 use NumPy
alone. Integer powers and parallel distances add 32 compiled cases. Each of
the 662 compiled cases has a corresponding failure and retry check.
The [compatibility suite](../../tests/test_numba_compatibility.py) reconciles
the 82 names with accelerated workloads against the experiment inventory.
These checks exclude engine adapters.

## Algebra review

The [algebra contracts](../../tests/test_algebra_contracts.py) cover 19
functions through 200 requirements and 2,266 cases. The deterministic
checks use independent real and vector formulas alongside the existing
[seeded reference suite](../../tests/test_numpy_quaternion_oracle.py).
They distinguish left and right divisors, check basis products in both
orders and both conventions, and exercise read-only broadcasting,
empty dimensions, invalid inputs and scalar result types.

The numerical cases include representable large and tiny values, subnormal
norms, and overflow. The `norm.overflow` case guards the Hamilton dataclass
regression on four coefficients of magnitude `1e308`. Performance qualification remains separate.

## Analytic review

The [analytic contracts](../../tests/test_analytic_contracts.py) cover 22
functions through 247 requirements and 2,852 cases. Complex-slice references
exercise nonreal values, the exact negative real axis and nearby vectors.
The suite checks noncommuting quaternion exponents, integer powers, zero
rules, small increments, overflow and invalid inputs.

At 127 and 128 samples, the tests check inverse functions and selected
logarithms against the expected branch and observe the compiled dispatcher.
They also check the exception type at both poles of `atan` and `atanh`.
These cases supplement the [randomized analytic oracle](../../tests/test_analytic_oracle.py).

## Attitude comparison, interpolation and rates

The [attitude contracts](../../tests/test_attitude_contracts.py) cover 19
functions through 215 requirements and 2,518 cases. Signed arcs distinguish
shortest paths from long arcs. Noncommuting rotations distinguish body
from world increments. A block matrix exponential supplies independent
Jacobian references. Sampled integration checks nonuniform time grids,
broadcasting, both methods and validation on empty output batches.

## Alignment, estimation and sampling

The [estimation contracts](../../tests/test_estimation_contracts.py) cover six
functions through 74 requirements and 862 cases. They check directional
alignment, weighted fits and means, tangent covariance, ambiguous inputs
and convergence limits. Fixed draws and seeded streams verify sample shape,
coefficient signs and repeatability. The [random oracle](../../tests/test_random_oracle.py)
separately checks empirical moments.

## Family audit

| Family | Names | Review first |
| --- | ---: | --- |
| Storage and rotation conversions | 23 | Reviewed for the declared cases. Keep acceleration and benchmark checks separate. |
| Algebra | 19 | Reviewed for the declared cases. Keep acceleration and benchmark checks separate. |
| Analytic functions | 22 | Reviewed for the declared cases, including selected compiled branches. |
| Comparison, interpolation and rates | 19 | Reviewed for the declared cases, including frames, sampled methods and Jacobian limits. |
| Alignment, estimation and sampling | 6 | Reviewed for the declared cases, including degeneracy, convergence and reproducibility. |

Review the 19 names with optional parameters against actual signatures.
Cover defaults, meaningful alternatives, rejection rules and documented
interactions. For example, test Euler angle axes with both component layouts.
Avoid meaningless combinations. For each family check inputs, return type,
shape, exception type, numerical tolerance and independent reference.
Identify any unimplemented desired operations explicitly before scope sign-off.

## Release checks

- Reconcile applicable NumPy routes with the [existing acceleration inventory](../../experiments/numba_coverage.py).
  Exercise both sides of dispatch thresholds, including absence and failure
  of optional acceleration. Confirm dispatch independently of result parity.
- [Compare scalar and batch benchmarks](VERIFICATION.md#compare-hot-paths-across-revisions) against a recorded base on the same
  machine. Separate cold import, compilation and warmed execution. Record
  environment, workload, repetitions and spread before setting thresholds.
- Run the focused verifier, full suite, lint, typing and package checks in
  the [verification guide](VERIFICATION.md). Verify hosted Python 3.9–3.15
  results separately. The strict coverage check runs on 3.12, 3.13 and 3.15.
- Check dependency-free scalar imports and NumPy usage from an installed
  wheel outside the checkout. Verify the source archive includes the
  registry and required test tooling. Confirm the wheel excludes the catalog
  and verification scripts.
- Require zero unreviewed names and zero uncovered required cases. List
  limitations and scoped exclusions for explicit release review. Passing
  tests alone do not authorize tagging or publishing.
