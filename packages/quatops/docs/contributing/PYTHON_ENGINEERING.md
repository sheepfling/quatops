# Python engineering in QuatOps

Use these rules for the installable package, checkout tools, tests and examples.
The [API guide](../API.md) defines consumer guarantees. This guide records
implementation decisions and the reasons for exceptions. A **must** is required.
A **should** is the default unless the change explains a concrete reason to
deviate. A **may** is optional.

## Compatibility decisions

The estimator under `packages/quatops-estimation` and the checkout-only
`qualification` suite use Python 3.12+ and native type statements. Keep their
dependencies out of the core distribution. Use independent estimator versions
and prefix its Git tags with `quatops-estimation-v`. Core version discovery
accepts numeric and `v`-prefixed release tags.

**Python 3.9 is intentional for the QuatOps core alpha and shared CLI.** Preserve it during cleanup,
typing and documentation work. The general Python 3.12 baseline and the
3.12/3.15 Numba checks do not change the package minimum. Raising the floor
requires an explicit breaking-change decision. Revisit these exceptions
together when that happens.

- The package metadata, Ruff target, Pyright target and oldest CI job must
  agree. Keep the installer and checkout commands usable on 3.9. Run mypy
  under each matrix interpreter. New mypy releases may no longer accept
  a 3.9 target, so the 3.9 job uses a compatible release.
- On 3.9, use built-in collection generics, assignment aliases and
  `TypeVar`. Use `Optional` and `Union` where runtime evaluation requires
  them. Postponing evaluation alone does not make `T | None` resolvable
  by `get_type_hints` or Pydantic on 3.9. Ruff must preserve runtime typing.
- Use explicit `__slots__` on frozen dataclasses when slots are needed.
  The generated `slots=True` option arrived later. Keep positional
  coefficient order, immutable record construction and pickle compatibility.
  Existing records store supplied values. Operations validate their inputs.
- Once the minimum permits, prefer native alias and type parameter syntax.
  Check callers first. A modern `type` alias cannot serve as a constructor,
  base class or `isinstance` target.

## Architecture and imports

Keep dependencies acyclic, including annotations and conditional imports.
The public Hamilton tuple module assembles exports from `_scalar_core` and
`_advanced`. Extended operations can depend on the core. Both depend on
shared types. The core must never import its consumers. Keep checkout tools,
test oracles and experiments out of the installed package's dependencies.
[Import tests](../../tests/test_import_architecture.py) check static edges.
Review dynamic selection and initialization side effects separately.

Import eagerly at module scope by default. Resolve cycles by moving the
responsibility or contract to its owner. Require a documented runtime need
for each local import. Ruff enforces `PLC0415`. Limit conditional selection
to application entry points and integration boundaries. Never hide a
missing required dependency. Use dynamic imports only for runtime-selected
modules behind a typed boundary.

- For justified deferral use [PEP 810](https://peps.python.org/pep-0810/).
  Put a literal, sorted `__lazy_modules__` list of fully qualified names
  after future imports and before ordinary imports. Older interpreters
  load them eagerly. Test both strategies. The exact dot fallback defers
  `fractions` on 3.15. Switch to native lazy syntax only at a 3.15 floor.
- Numba is optional even on older Python. Its imports belong at the first
  eligible batch so failure can be handled by the existing NumPy fallback.
  The benchmark worker measures cold imports and the standalone scalar
  experiment must run without NumPy. Keep these exceptions local.
- Prefer normal runtime imports. Review each `TYPE_CHECKING` guard and avoid
  blanket `TC` fixes. The component-first namespaces describe optional
  children without importing NumPy. The behavior registry references pytest
  types while its CSV command runs without site packages. Preserve runtime
  resolution of public annotations and framework fields.

### Import style and symbol references

Prefer direct imports for unambiguous functions, classes, constants, enums,
protocols and aliases. Keep annotations concise. For example, import
`EulerResult` from `quatops.typing` and annotate the return as `EulerResult`.
Use supported public paths. Package code can import its own private helpers
directly from their defining modules.

Retain qualification when it communicates a distinction. In a NumPy
implementation of `normalize`, `scalar.normalize` identifies the scalar
operation and prevents accidental recursion. In a component-first adapter,
`wxyz.rotate` identifies the trailing layout. Preserve conventional names
such as `np`. Resolve actual collisions with descriptive aliases, such as
`hamilton_random_quaternion` in the JPL implementation.

Use `__all__` to declare the API independently of imports. Never use wildcard
imports. Avoid underscore aliases for dependencies and extra forwarding
modules or re-exports just to shorten a reference. Import style must preserve
the dependency graph. Ruff groups standard library, third-party and
first-party imports. Run `python3 -m scripts.ci lint` to check them or
`.venv/bin/python -m ruff check --select I --fix src scripts tests experiments`
to sort a checkout. Review naming and namespace choices separately.

## Public modules and types

1. Put the module docstring first, then imports, then one literal, sorted
   `__all__` list or tuple. Include intentional re-exports. Never assemble
   the list from other modules, registries, globals or incremental updates.
   Ruff orders numeric suffixes naturally. Empty initializers may stay empty.
2. Keep imports conventional, including `numpy as np`. An accessible
   dependency is outside the supported API unless exported. Prefix internal
   modules and private helpers with an underscore. Use another package's
   public interfaces. Don't add forwarding layers or replicate a type in
   every module that mentions it.
3. Consumers must be able to import every type they need through a supported
   path. A type defined privately can have a public re-export. Check resolved
   identities, including nested aliases, attributes, properties and methods.
   Shared types belong in [quatops.typing](../../src/quatops/typing.py) only
   when users need them. Preserve the scalar import path without NumPy.
4. Annotate parameters, returns, model fields and public attributes. Infer
   `self`, `cls` and obvious locals. Choose the least restrictive input that
   supports the operations used. Prefer `Iterable` for traversal, `Iterator`
   for single-pass consumption, `Container` for membership, `Sized` for length,
   `Collection` for all three capabilities, `Sequence`
   for indexing, `Mapping` for lookup and a protocol for structural behavior.
   Require mutability only for actual mutation.
5. Return the precise promised representation. Check both a single input
   and a batch of length one. Preserve semantic record types. A return type
   that adds a union member can break existing static callers. Avoid
   `Any`, casts and suppressions as shortcuts. A dynamic callable proxy or
   NumPy coercion boundary must explain why a narrower type would be wrong.
6. Treat incompatible changes to names, import paths, annotations, defaults,
   errors, validation or serialization as breaking. Document the effect and
   migration in the changelog. Preserve supported behavior during refactors.

Use `Self` for subclass-preserving methods where supported. On 3.9 use a
bound type variable if needed to keep the scalar runtime dependency-free.
Use `Iterator` for lazy output unless callers need generator-specific methods.
Use direct attributes for known fields. Reserve reflection for generic code.

### Public API integrity and type ownership

Keep one authoritative definition per domain concept. Before adding a type,
trace the operation's annotations and runtime results to their definitions.
If consumers cannot import the original type, move it to the appropriate
module or intentionally re-export it through a public module's `__all__`.
Keep dependencies directed from consumers to the owner.

Do not create a duplicate record, wrapper, protocol, alias or conversion layer
to work around an inaccessible type. Retain a compatibility mechanism only
when an established public contract requires it. Document the contract it
preserves.

Check identity across supported import paths in
[`test_api_visibility.py`](../../tests/test_api_visibility.py). For example,
all backends return the same `quatops.typing.EulerResult` class. The plain
tuple backends share structural aliases in `_scalar_core`. Hamilton and JPL
record classes have different field orders for quaternions and retain their
own identities. Matching field types alone cannot establish equivalence.

## Type checking and review boundaries

Run `python3 -m scripts.ci mypy` against the package, checkout scripts and
four consumer examples. Keep unused-ignore detection enabled. The import
exceptions in `pyproject.toml` cover untyped optional acceleration and test
dependencies. Remove each when all supported versions supply stubs.

Run `python3 -m scripts.ci pyright` for the package and strict consumer
checks. Package-wide strict mode flags permitted access between internal
modules and incomplete NumPy and Numba types. Keep package diagnostics
enabled and extend strict coverage as those boundaries become typed.
Do not export helpers to satisfy a checker's visibility heuristic.

- NumPy accepts sequences, buffers and array providers through `asarray`.
  Keep the existing broad input annotations at those boundaries. A
  version-specific `ArrayLike` can exclude working callers. Validate shape,
  real dtype and finite conversion in the shared helpers. The 1.20 minimum
  predates `numpy.typing.NDArray`. Revisit dtype parameters when changing
  that floor, checking NumPy 1.x and 2.x consumers first.
  In `tests/typing_tests/numpy_consumer.py` only, Pyright permits missing
  type arguments and partially unknown members because NumPy 1.x assigns
  unknown parameters to bare `ndarray`. Keep the exact `assert_type`
  checks and revisit both diagnostics when the NumPy minimum changes.
- `EulerResult` serves scalar tuples and arbitrarily shaped array batches.
  Its fields stay dynamic so importing the scalar API never loads NumPy.
  Check actual scalar and batch shapes, dtypes and lock flags in tests.
- Preserve public string parameters for existing callers. Refine validated
  values internally, as in the body and world frame parser. Keep runtime
  checks for untyped callers even when a checker considers them redundant.

## Domain and implementation decisions

- Parse inputs once at the boundary. Preserve algebra, layout, component
  axis and frame independently. Use the [operation catalog](../operations.md)
  and existing validation helpers before adding a formula or invariant.
  Keep catalog I/O, registration and expensive fallback work out of imports
  and normal numerical paths.
- Use `Literal` for short closed sets, enums for reusable closed domains
  and validated values for extensible identifiers. When a direct literal
  alias drives runtime choices, use `get_args(Alias)` on the alpha baseline
  and `get_args(Alias.__value__)` for a future native alias. Validate inputs
  separately. Reject unsupported
  values. Use `NewType` only for static distinctions. Introducing a
  narrower input type to an existing signature requires compatibility review.
- Keep dependent data and behavior together. Use a lookup table when it
  removes duplicated decisions. Retain simple branches when order matters.
  Do not create a registry or a wrapper for a single straightforward choice.
- Prefer generated constructors and named alternatives. Use keyword-only
  options for new ambiguous inputs. Avoid hand-written argument binding.
  The component-first adapter preserves existing keyword calls and changes
  only the relevant axes. Its typed bindings must agree with the trailing
  functions and the public catalog. Lazy namespace imports keep NumPy
  optional. Type-checking imports must reflect actual runtime paths.
- Reserve `TypedDict` for actual dictionary contracts such as the serialized
  coverage rows. Use `Required` and `NotRequired` when key presence varies.
  Missing and nullable are independent. Use explicit keyword parameters for
  owned signatures and explicit variants for mutually exclusive outcomes.
  Use factories for mutable defaults. Frozen containers do not freeze their
  contents. Preserve structured diagnostics until presentation.
- Prefer built-in exceptions when sufficient. A public exception must be
  importable, documented and annotated. Keep diagnostic data read-only
  where practical, preserve exception chaining, and allow normal traceback,
  cause and note updates.

## Named records, collections and copying

### Choose the representation by role

- Distinct roles must have named fields, even when all values share one
  Python type. Apply this to multiple results, nested records, mapping keys
  and collection elements. Positional unpacking alone cannot define a record.
  Use a dataclass for a value object, a `NamedTuple` for positional interop
  and a Pydantic model for validated external data. For instance, the Euler
  sequence metadata names the axis indices, parity and rotation mode.
- Use `tuple[T, ...]` only for immutable collections of values with the same
  role. Keep a naturally produced list when callers can own it. Use
  `collections.abc.Set` for read-only set inputs. Read-only access, immutable
  membership and ownership are separate guarantees. Tuple members can be
  mutable or unhashable.
- Preserve mathematical coefficient tuples, vectors, axis-angle coordinates
  and matrix rows. Their positions encode the selected convention and layout.
  The existing public `swing_twist` result preserves the ordered factor pair
  across all backends. Changing its concrete type requires compatibility
  review. Prefer a named result for any new multi-result API.
- Keep positional tuples at the Numba kernel boundary for existing compiled
  signatures, at JSON object-pair hooks and where an external protocol
  prescribes them. Translate structured data into names when it leaves that
  boundary. Keep immutable dispatch keys compatible with existing lookups.
  Avoid expanding these exceptions to ordinary Python records.

Prefer frozen dataclasses with named arguments and field access. Python 3.9
lacks generated `kw_only` and `slots` options. Keep generated equality for
value objects. Internal array workspaces use identity equality because NumPy
comparison is elementwise. Preserve nominal quaternion equality and the
positional protocols of the public named tuples, pytest parameter rows and
existing tuple-keyed evidence maps. Introduce indexing, hashing, iteration
or truthiness only where the domain requires it.

### Preserve ownership and identity

- Reuse stable immutable objects. A matching record class alone cannot
  establish validity because the quaternion constructors accept unchecked
  fields. Same-layout converters validate first and can reuse a record
  containing built-in floats. Preserve coercion, coefficient reordering and
  the requested output type when a conversion is necessary.
- Avoid materializing inputs twice. Copy only for independent identity,
  isolation of mutable state or a required snapshot. Document observable
  snapshots including which nested values remain shared. For example, weight
  normalization needs one writable buffer because callers can supply shared,
  strided or read-only views. Preserve input arrays and aliases.
- Preserve dynamic types when copying. Use `dataclasses.replace` for a
  modified dataclass when normal initialization is intended. Unchanged fields
  remain shared. Pydantic `model_copy(update=...)` trusts updates, so validate
  external changes at the boundary. Use deep copies only for recursive
  isolation. Reserve `asdict` and `model_dump` for representation changes.
  Avoid round trips through mappings and helpers that only recreate values.
- Review every new positional group for distinct roles, every conversion for
  a required representation and every copy for the state it protects.
  Treat incompatible changes to collection types, named fields, unpacking
  and documented snapshot behavior as breaking changes.

## Validated models

Use Pydantic v2 where parsing, serialization or schema generation warrants
it. Keep it outside the numerical runtime. Use typed fields, native
constructors, `ConfigDict`, `model_validate` and `model_dump`. Prefer
`extra="forbid"` for controlled schemas and `frozen=True` for immutable
records. Select strictness according to the input contract. Enable default
validation for models with defaults unless an exception is documented. Never bypass validation on untrusted input.

Document public fields with `Annotated[T, Field(description=...)]`.
Omit defaults on required fields, including required nullable fields.
Use actual assignment defaults or `Field(default_factory=...)` for optional
inputs. Keep aliases, serialized names and requiredness stable. Prefer
declarative constraints, then typed field or model validators for invariants
that span values. Exclude private implementation details from schemas.

## Documentation and review

Public packages with an API, modules, classes, functions, properties and
methods need Google-style docstrings. Document construction on the class
or constructor. A concise sentence is sufficient when the contract is
clear. Explain units, axes, branch choices, meaningful errors and side
effects where relevant. Avoid restating annotations or copying a formula
into each backend. Cite the exact Solà group when mapped.

Before submitting, follow the [local verification guide](VERIFICATION.md).
Run `python3 -m scripts.ci` and run `python3 -m scripts.ci numba` for kernel
or dispatch changes. Check new APIs from an installed wheel, including
typing consumers. Review exceptions to these rules beside the affected
code or here, with the constraint and the condition for removal. Automated
checks cannot decide whether a domain model or a compatibility tradeoff
is appropriate.
