"""JPL NumPy API with its quaternion component axis last: ``(..., 4)``.

Each quaternion stores its scalar coefficient last, in ``xyzw`` order.

The product uses a negative vector cross term. Rotations are active and
right-handed; ``multiply(lhs, rhs)`` applies ``rhs`` first. The physically equivalent
Hamilton quaternion is ``(w, -x, -y, -z)``. Arrays use float64 with the same
validation and NumPy floating-point policy as the ``wxyz`` API.
"""

from typing import Any as _Any

import numpy as _np

from .._numpy import (
    _algebraic,
    _align_sign_samples,
    _analytic_samples,
    _binary,
    _canonicalize,
    _commutator_samples,
    _component_transform,
    _components,
    _conjugate_samples,
    _direction,
    _dot_quaternions,
    _euler_from_angles,
    _euler_to_angles,
    _factor,
    _from_axis_angle_samples,
    _from_rotation_matrix,
    _from_rotvec_samples,
    _from_two_vectors,
    _inverse_samples,
    _left_divide,
    _matrix_components,
    _multiply,
    _norm_samples,
    _norm_squared,
    _normalize_samples,
    _power,
    _result,
    _right_divide,
    _rotate,
    _rotation_distance,
    _rotations_equivalent,
    _scalar_part,
    _scale,
    _skew,
    _so3_jacobian,
    _to_axis_angle_samples,
    _to_rotvec_samples,
    _vector_part,
)

_SCALAR_LAST = True

def exp(q: _Any) -> _np.ndarray:
    """Return the algebraic quaternion exponential in this storage order."""
    return _algebraic(q, _SCALAR_LAST, "exp")


def log(q: _Any) -> _np.ndarray:
    """Return the principal algebraic quaternion logarithm in this order."""
    return _algebraic(q, _SCALAR_LAST, "log")


def sin(q: _Any) -> _np.ndarray:
    """Return the algebraic quaternion sine in this storage order."""
    return _algebraic(q, _SCALAR_LAST, "sin")


def cos(q: _Any) -> _np.ndarray:
    """Return the algebraic quaternion cosine in this storage order."""
    return _algebraic(q, _SCALAR_LAST, "cos")


def from_xyzw(q: _Any) -> _np.ndarray:
    """Return a copy of scalar-last ``(..., 4)`` quaternion values."""
    return _component_transform(q, True, True)


def to_xyzw(q: _Any) -> _np.ndarray:
    """Return a copy of the JPL quaternion in scalar-last order."""
    return _component_transform(q, True, True)


def from_wxyz(q: _Any) -> _np.ndarray:
    """Reorder scalar-first components into JPL scalar-last storage.

    This only changes layout; it does not change quaternion convention.
    """
    return _component_transform(q, False, True)


def to_wxyz(q: _Any) -> _np.ndarray:
    """Reorder JPL components to scalar-first layout without changing convention."""
    return _component_transform(q, True, False)


def from_hamilton(q: _Any) -> _np.ndarray:
    """Convert Hamilton wxyz to JPL xyzw, preserving the physical rotation.

    This changes convention as well as layout, without normalization.
    """
    return _component_transform(q, False, True, True, "Hamilton quaternion")


def to_hamilton(q: _Any) -> _np.ndarray:
    """Convert JPL xyzw to Hamilton wxyz without normalization."""
    return _component_transform(q, True, False, True, "JPL quaternion")


def conjugate(q: _Any) -> _np.ndarray:
    """Conjugate an xyzw quaternion without changing its magnitude."""
    return _conjugate_samples(q, _SCALAR_LAST)


def add(lhs: _Any, rhs: _Any) -> _np.ndarray:
    """Add JPL components with leading-axis broadcasting."""
    return _binary(lhs, rhs, _np.add)


def subtract(lhs: _Any, rhs: _Any) -> _np.ndarray:
    """Subtract JPL components with leading-axis broadcasting."""
    return _binary(lhs, rhs, _np.subtract)


def negate(q: _Any) -> _np.ndarray:
    """Negate every JPL quaternion component."""
    return _result(-_components(q, 4, "quaternion"))


def scale(q: _Any, factor: _Any) -> _np.ndarray:
    """Scale every JPL component by one finite real number."""
    return _scale(q, factor)


def multiply(lhs: _Any, rhs: _Any) -> _np.ndarray:
    """Return the JPL product; for active rotations, rhs acts first."""
    return _multiply(lhs, rhs, _SCALAR_LAST, -1)


def norm(q: _Any) -> _Any:
    """Return the norm as a float64 scalar or array of leading shape."""
    return _norm_samples(q)


def normalize(q: _Any) -> _np.ndarray:
    """Return unit quaternions; reject a zero quaternion anywhere in a batch."""
    return _normalize_samples(q)


def inverse(q: _Any) -> _np.ndarray:
    """Return multiplicative inverses; reject a zero quaternion in a batch."""
    return _inverse_samples(q, _SCALAR_LAST)


def divide(lhs: _Any, rhs: _Any) -> _np.ndarray:
    """Return the right quotient ``lhs * inverse(rhs)`` in JPL algebra."""
    return multiply(lhs, inverse(rhs))


def rotate(q: _Any, v: _Any) -> _np.ndarray:
    """Actively rotate vectors with a nonzero JPL quaternion.

    Leading quaternion and vector shapes broadcast. The scaled cross-product
    calculation rotates without normalizing or mutating the input values.
    """
    return _rotate(q, v, scalar_last=True, epsilon=-1)


def _canonical(q: _np.ndarray) -> _np.ndarray:
    """Choose sign from original xyzw, matching canonical physical rotation."""
    x, y, z, w = _np.moveaxis(q, -1, 0)
    first = _np.where(x != 0, x, _np.where(y != 0, y, z))
    # The Hamilton physical vector is (-x, -y, -z), so the JPL tie is negative.
    flip = (w < 0) | ((w == 0) & (first > 0))
    with _np.errstate(all="ignore"):
        out = _np.where(flip[..., None], -q, q)
    return _np.where(out == 0, 0.0, out)


def _from_unit_axis_angle(axis: _np.ndarray, angle: _np.ndarray) -> _np.ndarray:
    with _np.errstate(all="ignore"):
        half = angle * 0.5
        w = _np.cos(half)
        w = _np.where(_np.abs(angle) == _np.pi, 0.0, w)
        vector = -axis * _np.sin(half)[..., None]
        q = _np.concatenate((vector, w[..., None]), axis=-1)
    return _canonical(_result(q))


def from_axis_angle(a: _Any) -> _np.ndarray:
    """Convert (...,4) axis and radians to canonical JPL quaternions.

    Conversion explicitly normalizes the finite nonzero axis, including at
    zero angle. Trigonometric argument reduction at huge angles is platform
    dependent.
    """
    return _from_axis_angle_samples(a, -1, _SCALAR_LAST)


def from_rotvec(r: _Any) -> _np.ndarray:
    """Convert (...,3) axis-times-radian vectors to JPL quaternions."""
    return _from_rotvec_samples(
        _advanced_scalar.from_rotvec, r, -1, _SCALAR_LAST, True
    )


def _axis_angle(q: _Any) -> tuple:
    a = _components(q, 4, "quaternion")
    if _np.any(_np.all(a == 0, axis=-1)):
        raise ValueError("zero quaternion has no rotation")
    a = _canonical(a)
    # JPL's vector part is opposite the axis of the equivalent active rotation.
    axis, vector_scale, length = _direction(-a[..., :3], allow_zero=True)
    vscale = vector_scale[..., 0]
    magnitude = length[..., 0]
    w = a[..., 3]
    with _np.errstate(all="ignore"):
        scale = _np.maximum(w, vscale)
        angle = 2.0 * _np.arctan2((vscale / scale) * magnitude, w / scale)
        tiny = (w > 0) & (vscale <= w * 1e-8)
        v_mantissa, v_exponent = _np.frexp(vscale)
        w_mantissa, w_exponent = _np.frexp(w)
        small_angle = _np.ldexp(
            (2.0 * v_mantissa / w_mantissa) * magnitude,
            v_exponent - w_exponent,
        )
        angle = _np.where(tiny, small_angle, angle)
        axis = _np.where((angle == 0)[..., None], _np.array([1.0, 0.0, 0.0]), axis)
        axis = _np.where(axis == 0, 0.0, axis)
        angle = _np.where(angle == 0, 0.0, angle)
    return _result(axis), _result(angle)


def to_axis_angle(q: _Any) -> _np.ndarray:
    """Return (...,4) canonical physical axis and principal angle in radians."""
    return _to_axis_angle_samples(q, -1, _SCALAR_LAST)


def to_rotvec(q: _Any) -> _np.ndarray:
    """Return (...,3) canonical physical axis-times-angle vectors."""
    return _to_rotvec_samples(
        _advanced_scalar.to_rotvec, q, -1, _SCALAR_LAST, True
    )


def to_rotation_matrix(q: _Any) -> _np.ndarray:
    """Return active rotation matrices with shape (..., 3, 3)."""
    return _matrix_components(q, -1, True, "rotation")


def to_left_matrix(q: _Any) -> _np.ndarray:
    """Return left multiplication matrices with shape (..., 4, 4)."""
    return _matrix_components(q, -1, True, "left")


def to_right_matrix(q: _Any) -> _np.ndarray:
    """Return right multiplication matrices with shape (..., 4, 4)."""
    return _matrix_components(q, -1, True, "right")


def from_rotation_vector(r: _Any) -> _np.ndarray:
    """Convert a physical rotation vector in radians to a quaternion."""
    return from_rotvec(r)


def to_rotation_vector(q: _Any) -> _np.ndarray:
    """Extract the canonical physical rotation vector in radians."""
    return to_rotvec(q)


def sinh(q: _Any) -> _np.ndarray:
    """Return quaternion hyperbolic sine in the selected coefficient order."""
    return _algebraic(q, _SCALAR_LAST, "sinh")


def cosh(q: _Any) -> _np.ndarray:
    """Return quaternion hyperbolic cosine in the selected coefficient order."""
    return _algebraic(q, _SCALAR_LAST, "cosh")


def tanh(q: _Any) -> _np.ndarray:
    """Return quaternion hyperbolic tangent as sinh(q) / cosh(q)."""
    return _analytic_samples(_advanced_scalar.tanh, q, "tanh", _SCALAR_LAST, True)


def power(q: _Any, exponent: _Any) -> _np.ndarray:
    """Raise quaternions to an integer or principal real power."""
    return _power(q, exponent, _SCALAR_LAST, epsilon=-1)


def pow_real(q: _Any, exponent: _Any) -> _np.ndarray:
    """Raise quaternions to a principal real power."""
    return power(q, exponent)


def sqrt(q: _Any) -> _np.ndarray:
    """Return the principal quaternion square root."""
    return power(q, 0.5)


def slerp(q0: _Any, q1: _Any, t: _Any, shortest: bool = True) -> _np.ndarray:
    """Spherically interpolate rotations, preserving batch dimensions."""
    if not isinstance(shortest, bool):
        raise ValueError("shortest must be a bool")  # noqa: TRY004
    return _slerp_samples(q0, q1, t, _SCALAR_LAST, shortest)


def skew_matrix(v: _Any) -> _np.ndarray:
    """Return batched 3x3 cross-product matrices."""
    return _skew(v)


def so3_left_jacobian(r: _Any) -> _np.ndarray:
    """Return batched SO(3) left Jacobians."""
    return _so3_jacobian(r, 1)


def so3_right_jacobian(r: _Any) -> _np.ndarray:
    """Return batched SO(3) right Jacobians."""
    return _so3_jacobian(r, -1)


def so3_left_jacobian_inverse(r: _Any) -> _np.ndarray:
    """Return batched inverse SO(3) left Jacobians."""
    return _so3_jacobian(r, 1, True)


def so3_right_jacobian_inverse(r: _Any) -> _np.ndarray:
    """Return batched inverse SO(3) right Jacobians."""
    return _so3_jacobian(r, -1, True)


def integrate_angular_velocity(q: _Any, omega: _Any, dt: _Any, frame: str = "body") -> _np.ndarray:
    """Integrate constant physical angular velocity in body or world frame."""
    if frame not in ("body", "world"):
        raise ValueError("frame must be 'body' or 'world'")
    step = _factor(dt, "dt")
    angular = _components(omega, 3, "angular velocity")
    with _np.errstate(all="ignore"):
        delta = _result(angular * step)
    increment = from_rotation_vector(delta)
    attitude = normalize(q)
    product = multiply(attitude, increment) if frame == "body" else multiply(increment, attitude)
    return normalize(product)


def tan(q: _Any) -> _np.ndarray:
    """Return the algebraic quaternion tangent in JPL coefficient order."""
    return _analytic_samples(_advanced_scalar.tan, q, "tan", _SCALAR_LAST, True)


def dot(lhs: _Any, rhs: _Any) -> _np.ndarray:
    """Return the Euclidean coefficient dot product.

NumPy inputs preserve batch axes; compatible leading axes broadcast."""
    return _dot_quaternions(lhs, rhs)


def norm_squared(q: _Any) -> _np.ndarray:
    """Return the squared Euclidean coefficient norm.

NumPy inputs preserve batch axes; compatible leading axes broadcast."""
    return _norm_squared(q)


def right_divide(lhs: _Any, rhs: _Any) -> _np.ndarray:
    """Return the right quotient ``lhs * inverse(rhs)``.

NumPy inputs preserve batch axes; compatible leading axes broadcast."""
    return _right_divide(lhs, rhs, -1, _SCALAR_LAST)


def left_divide(lhs: _Any, rhs: _Any) -> _np.ndarray:
    """Return the left quotient ``inverse(lhs) * rhs``.

NumPy inputs preserve batch axes; compatible leading axes broadcast."""
    return _left_divide(lhs, rhs, -1, _SCALAR_LAST)


def rotation_distance(q0: _Any, q1: _Any) -> _np.ndarray:
    """Return the shortest geodesic angle between two rotations in radians.

NumPy inputs preserve batch axes; compatible leading axes broadcast."""
    return _rotation_distance(q0, q1, -1, _SCALAR_LAST)


def rotations_equivalent(q0: _Any, q1: _Any, atol: _Any = 1e-12) -> _np.ndarray:
    """Return whether two rotations differ by at most ``atol`` radians.

NumPy inputs preserve batch axes; compatible leading axes broadcast."""
    return _rotations_equivalent(q0, q1, atol, -1, _SCALAR_LAST)


def canonicalize(q: _Any) -> _np.ndarray:
    """Choose a deterministic sign while preserving the quaternion magnitude.

NumPy inputs preserve batch axes; compatible leading axes broadcast."""
    return _canonicalize(q, _SCALAR_LAST, -1)


def from_rotation_matrix(matrix: _Any, atol: _Any = 1e-8) -> _np.ndarray:
    """Convert a proper active 3x3 rotation matrix to a canonical unit q.

Orthogonality and determinant +1 are checked within the absolute tolerance.

NumPy inputs preserve batch axes; compatible leading axes broadcast."""
    return _from_rotation_matrix(matrix, -1, _SCALAR_LAST, atol)


def from_two_vectors(source: _Any, target: _Any) -> _np.ndarray:
    """Return the shortest active rotation mapping ``source`` onto ``target``.

Inputs must be nonzero. For antiparallel vectors, the half-turn axis is
chosen deterministically by crossing the source with its least-aligned
coordinate axis.

NumPy inputs preserve batch axes; compatible leading axes broadcast."""
    return _from_two_vectors(source, target, -1, _SCALAR_LAST)



from .._numpy import (
    _align_vectors,
    _boxminus_samples,
    _boxplus_samples,
    _from_homogeneous_matrix,
    _from_mrp_samples,
    _integrate_angular_velocity_samples,
    _make_sign_continuous,
    _nlerp_samples,
    _power_quaternion_samples,
    _quaternion_derivative_samples,
    _random_quaternion,
    _rotation_covariance,
    _rotation_mean,
    _slerp_samples,
    _squad_samples,
    _swing_twist_samples,
    _to_homogeneous_matrix_samples,
    _to_mrp_samples,
)
from . import scalar as _advanced_scalar


# Extended quaternion mathematics and attitude APIs.
def asin(q: _Any) -> _np.ndarray:
    """Return the principal JPL coefficient arcsine.

NumPy inputs preserve batch axes; compatible leading axes broadcast."""
    return _analytic_samples(_advanced_scalar.asin, q, "asin", _SCALAR_LAST, True)


def acos(q: _Any) -> _np.ndarray:
    """Return the principal JPL coefficient arccosine.

NumPy inputs preserve batch axes; compatible leading axes broadcast."""
    return _analytic_samples(_advanced_scalar.acos, q, "acos", _SCALAR_LAST, True)


def atan(q: _Any) -> _np.ndarray:
    """Return the principal JPL coefficient arctangent.

NumPy inputs preserve batch axes; compatible leading axes broadcast."""
    return _analytic_samples(_advanced_scalar.atan, q, "atan", _SCALAR_LAST, True)


def asinh(q: _Any) -> _np.ndarray:
    """Return the principal JPL coefficient inverse hyperbolic sine.

NumPy inputs preserve batch axes; compatible leading axes broadcast."""
    return _analytic_samples(_advanced_scalar.asinh, q, "asinh", _SCALAR_LAST, True)


def acosh(q: _Any) -> _np.ndarray:
    """Return the principal JPL coefficient inverse hyperbolic cosine.

NumPy inputs preserve batch axes; compatible leading axes broadcast."""
    return _analytic_samples(_advanced_scalar.acosh, q, "acosh", _SCALAR_LAST, True)


def atanh(q: _Any) -> _np.ndarray:
    """Return the principal JPL coefficient inverse hyperbolic tangent.

NumPy inputs preserve batch axes; compatible leading axes broadcast."""
    return _analytic_samples(_advanced_scalar.atanh, q, "atanh", _SCALAR_LAST, True)


def expm1(q: _Any) -> _np.ndarray:
    """Return ``exp(q)-1``, using a convergent series near zero.

NumPy inputs preserve batch axes; compatible leading axes broadcast."""
    return _analytic_samples(_advanced_scalar.expm1, q, "expm1", _SCALAR_LAST, True)


def log1p(q: _Any) -> _np.ndarray:
    """Return ``log(1+q)``, using a convergent series near zero.

NumPy inputs preserve batch axes; compatible leading axes broadcast."""
    return _analytic_samples(_advanced_scalar.log1p, q, "log1p", _SCALAR_LAST, True)


def log2(q: _Any) -> _np.ndarray:
    """Return the principal JPL quaternion logarithm to base two.

NumPy inputs preserve batch axes; compatible leading axes broadcast."""
    return _analytic_samples(_advanced_scalar.log2, q, "log2", _SCALAR_LAST, True)


def log10(q: _Any) -> _np.ndarray:
    """Return the principal JPL quaternion logarithm to base ten.

NumPy inputs preserve batch axes; compatible leading axes broadcast."""
    return _analytic_samples(_advanced_scalar.log10, q, "log10", _SCALAR_LAST, True)


def power_quaternion(q: _Any, exponent: _Any) -> _np.ndarray:
    """Raise ``q`` to a quaternion exponent as ``exp(exponent ⊙ log(q))``.

NumPy inputs preserve batch axes; compatible leading axes broadcast."""
    return _power_quaternion_samples(
        _advanced_scalar.power_quaternion, q, exponent, -1,
        _SCALAR_LAST, True,
    )


def commutator(lhs: _Any, rhs: _Any) -> _np.ndarray:
    """Return the JPL algebra commutator ``lhs⊙rhs - rhs⊙lhs``.

NumPy inputs preserve batch axes; compatible leading axes broadcast."""
    return _commutator_samples(lhs, rhs, -1, _SCALAR_LAST)


def scalar_part(q: _Any) -> _np.ndarray:
    """Return the real/scalar coefficient of a Hamilton ``wxyz`` value.

NumPy inputs preserve batch axes; compatible leading axes broadcast."""
    return _scalar_part(q, _SCALAR_LAST)


def vector_part(q: _Any) -> _np.ndarray:
    """Return the three imaginary coefficients of a Hamilton ``wxyz`` value.

NumPy inputs preserve batch axes; compatible leading axes broadcast."""
    return _vector_part(q, _SCALAR_LAST)


def quaternion_derivative(q: _Any, omega: _Any, frame: str = "body") -> _np.ndarray:
    """Return ``dq/dt`` for a right-handed physical angular rate.

NumPy inputs preserve batch axes; compatible leading axes broadcast."""
    return _quaternion_derivative_samples(q, omega, frame, -1, _SCALAR_LAST)


def integrate_angular_velocity_samples(
    q: _Any, omegas: _Any, times: _Any, frame: str = "body", method: str = "midpoint"
) -> _np.ndarray:
    """Integrate sampled rates with exact constant-rate increments.

NumPy inputs preserve batch axes; compatible leading axes broadcast."""
    return _integrate_angular_velocity_samples(
        _advanced_scalar.integrate_angular_velocity_samples, q, omegas, times, frame, method,
        epsilon=-1, array_scalar_last=True, function_scalar_last=True,
    )


def boxplus(q: _Any, delta: _Any, frame: str = "body") -> _np.ndarray:
    """Apply a local physical rotation-vector increment to an attitude.

NumPy inputs preserve batch axes; compatible leading axes broadcast."""
    return _boxplus_samples(
        _advanced_scalar.from_rotvec, q, delta, frame, -1, _SCALAR_LAST, True
    )


def boxminus(q: _Any, reference: _Any, frame: str = "body") -> _np.ndarray:
    """Return the physical local rotation vector from ``reference`` to ``q``.

NumPy inputs preserve batch axes; compatible leading axes broadcast."""
    return _boxminus_samples(
        _advanced_scalar.to_rotvec, q, reference, frame, -1, _SCALAR_LAST, True
    )


def nlerp(q0: _Any, q1: _Any, t: _Any, shortest: bool = True) -> _np.ndarray:
    """Normalized linear interpolation of JPL rotations.

NumPy inputs preserve batch axes; compatible leading axes broadcast."""
    return _nlerp_samples(
        _advanced_scalar.nlerp, q0, q1, t, shortest,
        array_scalar_last=_SCALAR_LAST, function_scalar_last=True,
    )


def squad(q0: _Any, q1: _Any, a: _Any, b: _Any, t: _Any) -> _np.ndarray:
    """Evaluate JPL SQUAD from endpoints and their control quaternions.

NumPy inputs preserve batch axes; compatible leading axes broadcast."""
    return _squad_samples(q0, q1, a, b, t, _SCALAR_LAST)


def align_sign(q: _Any, reference: _Any) -> _np.ndarray:
    """Choose the sign of ``q`` closest to ``reference`` without normalization.

NumPy inputs preserve batch axes; compatible leading axes broadcast."""
    return _align_sign_samples(q, reference)


def make_sign_continuous(quaternions: _Any) -> _np.ndarray:
    """Flip signs along a sequence so consecutive coefficient dots are nonnegative.

The first input sign and all quaternion magnitudes are preserved.

NumPy inputs preserve batch axes; compatible leading axes broadcast."""
    return _make_sign_continuous(_advanced_scalar.make_sign_continuous, quaternions)


def from_euler(angles: _Any, sequence: str = "xyz", *, degrees: bool = False,
               angle_axis: int = -1, component_axis: int = -1) -> _np.ndarray:
    """Construct a JPL rotation from extrinsic or intrinsic Euler angles.

NumPy inputs preserve batch axes; compatible leading axes broadcast."""
    return _euler_from_angles(angles, sequence, degrees=degrees,
                              angle_axis=angle_axis, component_axis=component_axis,
                              algebra_epsilon=-1, scalar_last=_SCALAR_LAST)


def to_euler(q: _Any, sequence: str = "xyz", gimbal_tolerance: float = 1e-12, *,
             degrees: bool = False, component_axis: int = -1,
             angle_axis: int = -1) -> _np.ndarray:
    """Extract principal Euler angles from an active JPL rotation.

NumPy inputs preserve batch axes; compatible leading axes broadcast."""
    return _euler_to_angles(q, sequence, degrees=degrees,
                            gimbal_tolerance=gimbal_tolerance,
                            component_axis=component_axis, angle_axis=angle_axis,
                            algebra_epsilon=-1, scalar_last=_SCALAR_LAST,
                            with_status=False)


def to_euler_with_status(q: _Any, sequence: str = "xyz", *, degrees: bool = False,
                         gimbal_tolerance: float = 1e-12,
                         component_axis: int = -1, angle_axis: int = -1) -> _Any:
    return _euler_to_angles(q, sequence, degrees=degrees,
                            gimbal_tolerance=gimbal_tolerance,
                            component_axis=component_axis, angle_axis=angle_axis,
                            algebra_epsilon=-1, scalar_last=_SCALAR_LAST,
                            with_status=True)


def from_mrp(sigma: _Any) -> _np.ndarray:
    """Convert modified Rodrigues parameters to a unit JPL quaternion.

NumPy inputs preserve batch axes; compatible leading axes broadcast."""
    return _from_mrp_samples(
        _advanced_scalar.from_mrp, sigma, -1, _SCALAR_LAST, True
    )


def to_mrp(q: _Any) -> _np.ndarray:
    """Convert a JPL attitude to principal modified Rodrigues parameters.

NumPy inputs preserve batch axes; compatible leading axes broadcast."""
    return _to_mrp_samples(
        _advanced_scalar.to_mrp, q, -1, _SCALAR_LAST, True
    )


def swing_twist(q: _Any, axis: _Any) -> tuple[_np.ndarray, _np.ndarray]:
    """Decompose a JPL attitude as ``swing ⊙ twist`` about an axis.

NumPy inputs preserve batch axes; compatible leading axes broadcast."""
    return _swing_twist_samples(q, axis, -1, _SCALAR_LAST)


def rotation_mean(quaternions: _Any, weights: _Any = None, method: str = "markley",
                  tolerance: _Any = 1e-12, max_iterations: int = 100) -> _np.ndarray:
    """Average JPL rotations by weighted Markley or intrinsic Karcher mean.

NumPy inputs preserve batch axes; compatible leading axes broadcast."""
    return _rotation_mean(_advanced_scalar.rotation_mean, quaternions, weights,
                          method, tolerance, max_iterations,
                          array_scalar_last=True, function_scalar_last=True)


def rotation_covariance(quaternions: _Any, mean: _Any = None, weights: _Any = None,
                        frame: str = "body") -> _np.ndarray:
    """Return weighted population covariance in a JPL local tangent frame.

NumPy inputs preserve batch axes; compatible leading axes broadcast."""
    return _rotation_covariance(_advanced_scalar.rotation_covariance, quaternions,
                                mean, weights, frame,
                                array_scalar_last=True, function_scalar_last=True)


def align_vectors(source: _Any, target: _Any, weights: _Any = None) -> _np.ndarray:
    """Solve the weighted Wahba problem with a native JPL quaternion result.

NumPy inputs preserve batch axes; compatible leading axes broadcast."""
    return _align_vectors(_advanced_scalar.align_vectors, source, target, weights,
                          array_scalar_last=True, function_scalar_last=True)


def random_quaternion(size: _Any = None, rng: _Any = None) -> _np.ndarray:
    """Draw a uniform unit JPL quaternion on S3 using Shoemake's method.

NumPy inputs preserve batch axes; compatible leading axes broadcast."""
    return _random_quaternion(size, rng, -1, _SCALAR_LAST)


def random_rotation(size: _Any = None, rng: _Any = None) -> _np.ndarray:
    """Draw a uniform SO(3) attitude, represented by a unit quaternion.

NumPy inputs preserve batch axes; compatible leading axes broadcast."""
    return random_quaternion(size, rng)


def to_homogeneous_matrix(q: _Any, translation: _Any = (0.0, 0.0, 0.0)) -> _np.ndarray:
    """Return a 4x4 homogeneous matrix for a JPL attitude and translation.

NumPy inputs preserve batch axes; compatible leading axes broadcast."""
    return _to_homogeneous_matrix_samples(q, translation, -1, _SCALAR_LAST)


def from_homogeneous_matrix(matrix: _Any, atol: _Any = 1e-8) -> _np.ndarray:
    """Validate a rigid 4x4 transform and return its native JPL rotation.

NumPy inputs preserve batch axes; compatible leading axes broadcast."""
    return _from_homogeneous_matrix(
        matrix, -1, atol, array_scalar_last=_SCALAR_LAST,
    )


def so3_adjoint(q: _Any) -> _np.ndarray:
    """Return the SO(3) adjoint matrix, equal to the active rotation matrix.

NumPy inputs preserve batch axes; compatible leading axes broadcast."""
    return _matrix_components(q, -1, _SCALAR_LAST, "rotation")


__all__ = [
    "acos",
    "acosh",
    "add",
    "align_sign",
    "align_vectors",
    "asin",
    "asinh",
    "atan",
    "atanh",
    "boxminus",
    "boxplus",
    "canonicalize",
    "commutator",
    "conjugate",
    "cos",
    "cosh",
    "divide",
    "dot",
    "exp",
    "expm1",
    "from_axis_angle",
    "from_euler",
    "from_hamilton",
    "from_homogeneous_matrix",
    "from_mrp",
    "from_rotation_matrix",
    "from_rotation_vector",
    "from_rotvec",
    "from_two_vectors",
    "from_wxyz",
    "from_xyzw",
    "integrate_angular_velocity",
    "integrate_angular_velocity_samples",
    "inverse",
    "left_divide",
    "log",
    "log1p",
    "log2",
    "log10",
    "make_sign_continuous",
    "multiply",
    "negate",
    "nlerp",
    "norm",
    "norm_squared",
    "normalize",
    "pow_real",
    "power",
    "power_quaternion",
    "quaternion_derivative",
    "random_quaternion",
    "random_rotation",
    "right_divide",
    "rotate",
    "rotation_covariance",
    "rotation_distance",
    "rotation_mean",
    "rotations_equivalent",
    "scalar_part",
    "scale",
    "sin",
    "sinh",
    "skew_matrix",
    "slerp",
    "so3_adjoint",
    "so3_left_jacobian",
    "so3_left_jacobian_inverse",
    "so3_right_jacobian",
    "so3_right_jacobian_inverse",
    "sqrt",
    "squad",
    "subtract",
    "swing_twist",
    "tan",
    "tanh",
    "to_axis_angle",
    "to_euler",
    "to_euler_with_status",
    "to_hamilton",
    "to_homogeneous_matrix",
    "to_left_matrix",
    "to_mrp",
    "to_right_matrix",
    "to_rotation_matrix",
    "to_rotation_vector",
    "to_rotvec",
    "to_wxyz",
    "to_xyzw",
    "vector_part",
]
