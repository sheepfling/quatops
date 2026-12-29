# Hamilton, JPL and Solà

Choose Hamilton for new code. When importing an attitude, identify the
product, storage order, action and map direction separately. Start with
the [QuatOps contract](../docs/API.md#convention-storage-and-rotation).

## Trace an implementation

Open the docstring of [JPL multiply](../src/quatops/jpl/scalar.py) for
the basis products in (144–145). To find every mapped identity, including
the ordered composition check, run this from `packages/quatops`.

```sh
python3 -m scripts.core_catalog --find multiply --convention JPL \
  --representation tuple --references
```

Each `sola` entry identifies the source page, equation range and expected
pytest invocation. For (189), the paper gives the ordered product and the
test checks its local derivatives too. The `derivation` field explains that
step. For (124–135), `quatops_note` separates the interpolation formula
from the library's sign and extrapolation options. See the
[verification guide](../docs/contributing/VERIFICATION.md#check-a-solà-equation)
for measured results.

## Rebuild the illustrated notes

[conventions.tex](conventions.tex) is an original two-page QuatOps companion.
Page 1 derives the product signs and composition rule. Page 2 compares two
quarter turns and explains why Solà’s equation 156 can look like a
conversion with no sign change. The diagrams are editable TikZ.

From `packages/quatops` with [Tectonic](https://tectonic-typesetting.github.io/)
on your path, run

```sh
mkdir -p build/references
tectonic --untrusted -o build/references references/conventions.tex
```

Open `build/references/conventions.pdf`. The first build may download TeX
packages. Only the LaTeX source belongs in Git. Neither TeX nor the research
folder is needed to import QuatOps or verify the numerical tests.

## What to compare

| Question | Published reference | Reproducible check |
| --- | --- | --- |
| Which signs change with algebra and direction? | [Joan Solà (2017), Table 2](https://arxiv.org/pdf/1711.02508v1#page=34), (146) and (156) | [Frame direction](../tests/test_sola_oracle.py) uses a 120° turn cycling X → Y → Z → X. Keeping raw coefficients in JPL gives the transpose. |
| When do the operands swap? | [Sommer et al. (2018), §I-A (2)](https://arxiv.org/pdf/1801.07478#page=2) | Compare raw products in one layout, then convert both operands at fixed action and keep their order. |
| How can I identify the product from a matrix? | [Trawny and Roumeliotis (2005), TR 2005-002, (9)](https://mediawiki.isr.tecnico.ulisboa.pt/images/d/db/Indirect_Kalman_Filter_for_3D_Attitude_Estimation.pdf#page=4) | Check the negative skew block in the scalar-last **left** product operator. A right product has the other sign. |
| What does JPL’s SPICE toolkit expect? | [NAIF CSPICE, qxq_c, Quaternion Styles](https://naif.jpl.nasa.gov/pub/naif/toolkit_docs/C/cspice/qxq_c.html) | For the same matrix, engineering `(x,y,z,w)` becomes SPICE `(w,-x,-y,-z)`. |

The [product tests](../tests/test_convention_products.py) check these
formulas, including a pair of noncommuting rotations. They exercise QuatOps
without running CSPICE or an external attitude filter.

## Edition and provenance

Joan Solà’s [Quaternion kinematics for the error-state Kalman filter](https://arxiv.org/abs/1711.02508)
is the primary source. All locators use the 95-page public v1 PDF, submitted
3 November 2017. The consulted PDF has SHA-256
`6a3d3d3933c425eb6cef049290c2b48b71a90f5189e9810575d83d3a922faaca`.
The separate 93-page October study source predates the added composition
equation. See the [formula notes](../docs/API.md#solà-formula-notes) for
the numbering shift, editorial corrections and approximation limits.
These are QuatOps observations. The original paper and private reconstruction
are excluded from this checkout.

## Equation map

Use [arXiv v1](https://arxiv.org/pdf/1711.02508v1) for page and equation
numbers. The [CSV](../docs/sola_equations.csv) covers §§1–4 through
(229c). The filter equations and appendices are outside this review.
[Local CI](../docs/contributing/VERIFICATION.md#check-a-solà-equation)
requires direct numerical checks for each of the 56 mapped groups.
The checks exercise the properties in the CSV's `scope` column on selected
inputs. They do not prove every intermediate step or cover all inputs.
The other 15 groups contain background or possible extensions.

The [identity tests](../tests/test_sola_oracle.py) use active rotations
in a right-handed frame. Read the mapping with these conventions in mind.

- The paper's Hamilton coefficients are scalar first. For the same active
  rotation in JPL, negate the vector part and apply the backend's storage
  order. Changing transform direction as well would add a second
  conjugation, as in [equation 156](https://arxiv.org/pdf/1711.02508v1#page=38).
- Physical rotation vectors are in radians. The algebraic exponential takes
  a pure half-angle. Choose the principal hemisphere before doubling the
  algebraic logarithm. Opposite signs represent the same rotation.
- Body increments multiply on the right and world increments on the left.
  With right increments on both inputs and the output of a composition
  `Q R`, the Jacobians are `R.T` and the identity. See
  [§4.3.5](https://arxiv.org/pdf/1711.02508v1#page=43). Older copies may
  start local perturbations at (189). The public edition starts them at (190).
- [Equation 188](../tests/test_matrix_oracle.py) differentiates with respect
  to rotation-vector coordinates. Its centered difference check includes
  zero, a tiny angle, a general rotation and a half-turn.

Three groups remain candidates for API review. Equations 171–174 use the
ambient sandwich derivative, whereas `rotate` removes scale. Equations
216–217 sample the right endpoint. Equation 227 adds a changing-axis
correction. The sampled midpoint test checks exact integration for linear
speed on a fixed axis (228–229).

Run the focused checks from a configured checkout with

```sh
.venv/bin/python -m pytest -q tests/test_sola_oracle.py \
  tests/test_matrix_oracle.py tests/test_convention_products.py
python3 -m scripts.ci coverage
```
