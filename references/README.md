# Quaternion math references

Use Joan Solà's [Quaternion kinematics for the error-state Kalman filter](https://arxiv.org/abs/1711.02508)
as a cross-check. Record the edition, section and equation when comparing
formulas. Check the convention and domain before applying an identity.

See the [formula notes](../docs/API.md#solà-formula-notes) for the five
source discrepancies and their effect on quaternion calculations.

## Equation map

Use [arXiv v1](https://arxiv.org/pdf/1711.02508v1) for page and equation
numbers. The [CSV](../docs/sola_equations.csv) covers §§1–4 through
(229c). The filter equations and appendices are outside this review.
[Local CI](../docs/contributing/VERIFICATION.md#check-a-solà-equation)
requires direct numerical checks for each of the 55 mapped groups.
The checks exercise the properties in the CSV's `scope` column on selected
inputs. They do not prove every intermediate step or cover all inputs.
The other 16 groups contain background or possible extensions.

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
.venv/bin/python -m pytest -q tests/test_sola_oracle.py tests/test_matrix_oracle.py -k sola
```

## Local working copies

Keep private sources, annotations and renderings under `references/private/`.
Git ignores that directory and the source distribution excludes this tree.
Tests must run without those files. Keep public tests self-contained and
cite publicly accessible equations.
