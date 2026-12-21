# Quaternion math references

Use Joan Solà's [Quaternion kinematics for the error-state Kalman filter](https://arxiv.org/abs/1711.02508)
as a cross-check. Record the edition, section and equation when comparing
formulas. Check the convention and domain before applying an identity.

## First check

[Section 4.3.4, equation 188](https://arxiv.org/pdf/1711.02508#page=43)
gives the derivative of an actively rotated vector with respect to the three
rotation-vector coordinates. The [matrix test](../tests/test_matrix_oracle.py)
combines the QuatOps rotation matrix and SO(3) right Jacobian and compares
them with centered differences of SciPy rotations. It covers zero, a tiny
angle, a general rotation and a half-turn in both conventions.

Run just this check from a configured checkout with

```sh
.venv/bin/python -m pytest -q tests/test_matrix_oracle.py -k sola
```

## Local working copies

Keep private sources, annotations and renderings under `references/private/`.
Git ignores that directory and the source distribution excludes this tree.
Tests must run without those files. Keep public tests self-contained and
cite publicly accessible equations.
