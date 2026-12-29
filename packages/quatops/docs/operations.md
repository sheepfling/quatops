# Quaternion operations

For new code, start with `quatops.python.hamilton` for Python tuples or
`quatops.numpy.hamilton.wxyz` for NumPy batches. When an interface requires
the JPL product, choose a JPL module explicitly.

## Common tasks

| I want to… | Call | Check |
| --- | --- | --- |
| Rotate a vector | `rotate` | Active, right-handed action |
| Compose rotations | `multiply` | In `multiply(a, b)`, b acts first |
| Reverse a rotation | `inverse` | The input must be nonzero |
| Interpolate rotations | `slerp` | Use a fraction from 0 to 1 between endpoints |
| Convert a rotation matrix | `from_rotation_matrix` | Supply a proper 3×3 rotation |
| Integrate gyroscope samples | `integrate_angular_velocity_samples` | Check the rate frame and time intervals |
| Compare orientations | `rotation_distance` | Shortest angle in radians |
| Convert Hamilton to JPL | `from_hamilton` | Call on the JPL backend with Hamilton wxyz input |

Call the function on your [selected module](API.md#representations-and-construction).
Check the [convention table](API.md#convention-storage-and-rotation) before
mixing sources. Scalar-last storage alone cannot identify the algebra.

Search a checkout by task or function name without installing dependencies.

```sh
python3 -m scripts.core_catalog --find "compose rotations" \
  --representation tuple --convention Hamilton
python3 -m scripts.core_catalog --find "rotation matrix" \
  --representation numpy --order wxyz --axis last --convention Hamilton
```

Spaces, hyphens and underscores are interchangeable. Exact names take
priority. Task phrases and name fragments appear before related descriptions.
For equally relevant matches, Hamilton tuples and then Hamilton wxyz batches
come first. Use filters for known layouts. An empty list means no match under
those filters.

## Algebra

| Task | Functions | Result or rule |
| --- | --- | --- |
| Read coefficients | `scalar_part`, `vector_part` | Real component or three-vector |
| Combine coefficients | `add`, `subtract`, `negate`, `scale` | Quaternion, with a real scale factor |
| Measure size and similarity | `norm`, `norm_squared`, `dot` | Real values in coefficient space |
| Remove magnitude | `normalize` | Unit quaternion, preserving sign |
| Multiply | `multiply`, `commutator` | Ordered product or difference of opposite products |
| Reverse or invert | `conjugate`, `inverse` | Only the inverse divides by squared norm |
| Divide on the right | `divide`, `right_divide` | Multiply by the inverse of the second operand |
| Divide on the left | `left_divide` | Invert the first operand and multiply by the second |
| Represent products | `to_left_matrix`, `to_right_matrix` | 4×4 coefficient multiplication matrices |

See [product and division rules](API.md#shared-operations) and
[matrix layouts](API.md#matrix-representations).

## Analytic functions

| Task | Functions | Result or rule |
| --- | --- | --- |
| Exponentiate or take logarithms | `exp`, `log`, `log2`, `log10` | Quaternion exponential or principal logarithm |
| Preserve small increments | `expm1`, `log1p` | Exponential minus one or logarithm of one plus the input |
| Apply real powers | `power`, `pow_real`, `sqrt` | Integer or real exponent, or principal square root |
| Apply a quaternion exponent | `power_quaternion` | Product order matters |
| Evaluate circular functions | `sin`, `cos`, `tan`, `asin`, `acos`, `atan` | Quaternion value |
| Evaluate hyperbolic functions | `sinh`, `cosh`, `tanh`, `asinh`, `acosh`, `atanh` | Quaternion value |

See [powers and branches](API.md#algebraic-functions) and
[inverse functions](API.md#inverse-functions-and-stable-logarithms).

## Storage and rotation conversions

| Task | Functions | Result or rule |
| --- | --- | --- |
| Change coefficient order | `from_wxyz`, `to_wxyz`, `from_xyzw`, `to_xyzw` | Preserve the convention |
| Convert convention (JPL only) | `from_hamilton`, `to_hamilton` | Hamilton side always uses scalar first |
| Apply a rotation | `rotate` | Active rotation of a three-vector |
| Convert axis and angle | `from_axis_angle`, `to_axis_angle` | Axis followed by angle in radians |
| Convert rotation vectors | `from_rotvec`, `to_rotvec`, `from_rotation_vector`, `to_rotation_vector` | Axis scaled by radians, with long and short spellings |
| Convert Euler angles | `from_euler`, `to_euler`, `to_euler_with_status` | Angle triple with optional gimbal-lock flag |
| Convert modified Rodrigues parameters | `from_mrp`, `to_mrp` | Principal three-vector on extraction |
| Convert rotation matrices | `from_rotation_matrix`, `to_rotation_matrix` | Proper 3×3 rotation |
| Embed or extract rotation | `from_homogeneous_matrix`, `to_homogeneous_matrix` | 4×4 transform, translation discarded on extraction |
| Factor about an axis | `swing_twist` | Ordered pair of unit quaternions |

See [angle conventions](API.md#axis-angle-and-rotation-vector-conversions)
and [Euler sequences and singularities](API.md#attitude-conversions-alignment-statistics-and-random-sampling).

## Attitude comparison, interpolation and rates

| Task | Functions | Result or rule |
| --- | --- | --- |
| Choose signs | `canonicalize`, `align_sign`, `make_sign_continuous` | Deterministic, reference-relative or successive signs |
| Compare attitudes | `rotation_distance`, `rotations_equivalent` | Shortest angle in radians or tolerance test |
| Interpolate | `slerp`, `nlerp`, `squad` | Spherical, normalized linear or controlled spherical blend |
| Apply or recover a local change | `boxplus`, `boxminus` | Updated attitude or tangent rotation vector |
| Differentiate | `quaternion_derivative` | Coefficient rate for body or world angular velocity |
| Integrate rates | `integrate_angular_velocity`, `integrate_angular_velocity_samples` | Final unit attitude for constant or sampled rates |
| Map vectors | `skew_matrix`, `so3_adjoint` | 3×3 cross-product or rotation matrix |
| Linearize rotation increments | `so3_left_jacobian`, `so3_right_jacobian`, `so3_left_jacobian_inverse`, `so3_right_jacobian_inverse` | 3×3 differential maps |

See [sequence shapes and frame choices](API.md#local-attitude-interpolation-and-sampled-rates)
and [Jacobian conventions](API.md#slerp-so3-jacobians-and-angular-velocity).

## Alignment, estimation and sampling

| Task | Functions | Result or rule |
| --- | --- | --- |
| Align directions | `from_two_vectors`, `align_vectors` | Shortest rotation for one pair or weighted fit for multiple pairs |
| Summarize attitudes | `rotation_mean`, `rotation_covariance` | Markley or intrinsic mean, or 3×3 tangent covariance |
| Draw attitudes | `random_quaternion`, `random_rotation` | Uniform unit quaternions with unrestricted sign |

See [weights, sample axes and generators](API.md#attitude-conversions-alignment-statistics-and-random-sampling).

## Query coverage

The [behavior registry](behavior_contracts.json) separately enumerates
reviewed requirements for each function. Use
[behavioral verification](contributing/VERIFICATION.md#behavioral-verification)
to query individual cases and identify unreviewed functions.

The [versioned JSON catalog](operations.json) records the expected API and
primary checks. CI compares the full tables above with its function names,
categories, tasks, rules and supported conventions. Export one row per function
and module from a checkout with any supported Python interpreter. Only
the standard library is needed.

```sh
python3 -m scripts.core_catalog > catalog.csv
```

Add `--references` to a lookup to see the [Solà equation groups](sola_equations.csv)
and expected backend tests for each matching operation.

```sh
python3 -m scripts.core_catalog --find from_hamilton --representation tuple --references
```

The result points to (146) for a fixed map and (156) when direction also
changes. An empty `sola` list means no direct equation mapping. An empty
top-level list means no matching API.

Run `python3 -m scripts.ci coverage` from the repository root.
Filter `build/core-coverage/coverage.csv` by operation and backend, or
`build/core-coverage/behaviors.csv` by convention, layout, route and status.
See [formula notes and source editions](API.md#solà-formula-notes) for corrections.
Filter `build/core-coverage/sola.csv` by `kind = identity` for direct checks.
[Local CI and coverage queries](contributing/VERIFICATION.md) explain the
checks and the combined JSON report.

## Alpha boundary and verification

The [numerical limits](API.md#conventions-and-errors) apply throughout.
Extreme float64 cancellation remains [open](https://github.com/sheepfling/quatops/issues/6).
Named aerospace helpers, game integrations and experimental frame converters
are outside this alpha's supported scope. The base engine utilities remain packaged.
The experimental converter packages are absent. See [current scope](API.md#current-scope) for
other exclusions.

The [verification guide](contributing/VERIFICATION.md) gives the core check.
The [oracle map](contributing/ORACLE_COVERAGE.md#coverage-map-and-branch-policies)
links the mathematical references and boundary tests by family.
