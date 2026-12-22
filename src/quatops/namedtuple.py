"""Named-field scalar quaternions with the same operations as ``scalar``.

``Quaternion`` is an immutable, scalar-first tuple with named components.
Its constructor stores its arguments as supplied; operations validate finite
real components and return floats. No operation implicitly normalizes input.
"""

from __future__ import annotations as _annotations

from collections.abc import Iterable as _Iterable
from math import hypot as _hypot
from math import isfinite as _isfinite
from typing import NamedTuple as _NamedTuple

from . import scalar as _scalar
from ._euler_types import EulerResult
from ._typing import FloatLike as _FloatLike
from ._typing import FloatT as _FloatT


class Quaternion(_NamedTuple):
    """A scalar-first quaternion, with fields ``w``, ``x``, ``y``, ``z``.

    Construction does not validate, convert, or normalize the supplied values.
    Operations validate and return float-valued components. Equality requires
    another Hamilton ``Quaternion``; tuple conversion remains available through
    iteration and ``tuple(q)``.
    """

    w: float
    x: float
    y: float
    z: float

    def __eq__(self, other: object) -> bool:
        if type(other) is not type(self):
            return False
        return tuple.__eq__(self, other)

    def __ne__(self, other: object) -> bool:
        return not self.__eq__(other)

    def __hash__(self) -> int:
        return tuple.__hash__(self)


def _quaternion(q: _Iterable[_FloatT]) -> Quaternion:
    return Quaternion(*_scalar._quaternion(q))


def from_xyzw(q: _Iterable[_FloatT]) -> Quaternion:
    """Convert scalar-last ``(x, y, z, w)`` to a named quaternion."""
    x, y, z, w = _scalar._quaternion(q)
    return Quaternion(w, x, y, z)


def to_xyzw(q: _Iterable[_FloatT]) -> tuple[float, float, float, float]:
    """Return scalar-last ``(x, y, z, w)`` as a plain tuple.

    This result is not a ``Quaternion``: its order does not match that type's
    named fields.
    """
    w, x, y, z = _scalar._quaternion(q)
    return x, y, z, w


def from_wxyz(q: _Iterable[_FloatT]) -> Quaternion:
    """Construct a quaternion from scalar-first components."""
    return _quaternion(q)


def to_wxyz(q: _Iterable[_FloatT]) -> tuple[float, float, float, float]:
    """Return scalar-first components as a plain tuple."""
    return _scalar._quaternion(q)


def conjugate(q: _Iterable[_FloatT]) -> Quaternion:
    """Return the conjugate, preserving the quaternion's magnitude."""
    w, x, y, z = _scalar._quaternion(q)
    return Quaternion(w, -x, -y, -z)


def add(lhs: _Iterable[_FloatT], rhs: _Iterable[_FloatT]) -> Quaternion:
    """Add quaternion components and return a namedtuple Quaternion."""
    w, x, y, z = _scalar._quaternion(lhs)
    a, b, c, d = _scalar._quaternion(rhs)
    return Quaternion(*_scalar._checked((w + a, x + b, y + c, z + d)))


def subtract(lhs: _Iterable[_FloatT], rhs: _Iterable[_FloatT]) -> Quaternion:
    """Subtract quaternion components and return a namedtuple Quaternion."""
    w, x, y, z = _scalar._quaternion(lhs)
    a, b, c, d = _scalar._quaternion(rhs)
    return Quaternion(*_scalar._checked((w - a, x - b, y - c, z - d)))


def negate(q: _Iterable[_FloatT]) -> Quaternion:
    """Negate every component and return a namedtuple Quaternion."""
    w, x, y, z = _scalar._quaternion(q)
    return Quaternion(-w, -x, -y, -z)


def scale(q: _Iterable[_FloatT], factor: _FloatLike) -> Quaternion:
    """Scale every component by a finite real number."""
    value = _scalar._real_scalar(factor, "factor")
    w, x, y, z = _scalar._quaternion(q)
    return Quaternion(*_scalar._checked((value*w, value*x, value*y, value*z)))


def multiply(lhs: _Iterable[_FloatT], rhs: _Iterable[_FloatT]) -> Quaternion:
    """Return the Hamilton product ``lhs * rhs`` (``rhs`` acts first)."""
    w, x, y, z = _scalar._quaternion(lhs)
    a, b, c, d = _scalar._quaternion(rhs)
    values = (
        w*a - x*b - y*c - z*d,
        w*b + x*a + y*d - z*c,
        w*c - x*d + y*a + z*b,
        w*d + x*c - y*b + z*a,
    )
    return Quaternion(*_scalar._checked(values))


def norm(q: _Iterable[_FloatT]) -> float:
    """Return the Euclidean norm without normalizing."""
    result = _hypot(*_scalar._quaternion(q))
    if not _isfinite(result):
        raise OverflowError("quaternion norm is too large for a float")
    return result


def normalize(q: _Iterable[_FloatT]) -> Quaternion:
    """Return a unit quaternion; reject zero, NaN, and infinity."""
    _, parts = _scalar._scaled(_scalar._quaternion(q))
    length = _hypot(*parts)
    return Quaternion(*(value / length for value in parts))


def inverse(q: _Iterable[_FloatT]) -> Quaternion:
    """Return the multiplicative inverse of a nonzero quaternion."""
    scale, parts = _scalar._scaled(_scalar._quaternion(q))
    denominator = sum(value * value for value in parts)
    w, x, y, z = parts
    values = (w / denominator / scale, -x / denominator / scale,
              -y / denominator / scale, -z / denominator / scale)
    return Quaternion(*_scalar._checked(values))


def divide(lhs: _Iterable[_FloatT], rhs: _Iterable[_FloatT]) -> Quaternion:
    """Return the right quotient ``lhs * inverse(rhs)``."""
    return Quaternion(*_scalar.divide(lhs, rhs))


rotate = _scalar.rotate
to_rotation_matrix = _scalar.to_rotation_matrix
to_left_matrix = _scalar.to_left_matrix
to_right_matrix = _scalar.to_right_matrix

def sinh(q: _Iterable[_FloatT]) -> Quaternion:
    """Return the algebraic hyperbolic sine as a named quaternion."""
    return Quaternion(*_scalar.sinh(q))


def cosh(q: _Iterable[_FloatT]) -> Quaternion:
    """Return the algebraic hyperbolic cosine as a named quaternion."""
    return Quaternion(*_scalar.cosh(q))


def tanh(q: _Iterable[_FloatT]) -> Quaternion:
    """Return the algebraic hyperbolic tangent as a named quaternion."""
    return Quaternion(*_scalar.tanh(q))


def power(q: _Iterable[_FloatT], exponent: _FloatLike) -> Quaternion:
    """Return an integer or principal real power as a named quaternion."""
    return Quaternion(*_scalar.power(q, exponent))


def pow_real(q: _Iterable[_FloatT], exponent: _FloatLike) -> Quaternion:
    """Return the principal real power as a named quaternion."""
    return Quaternion(*_scalar.pow_real(q, exponent))


def sqrt(q: _Iterable[_FloatT]) -> Quaternion:
    """Return the principal square root as a named quaternion."""
    return Quaternion(*_scalar.sqrt(q))


def slerp(q0: _Iterable[_FloatT], q1: _Iterable[_FloatT], t: _FloatLike,
          shortest: bool = True) -> Quaternion:
    """Spherically interpolate rotations; allow extrapolation beyond [0, 1]."""
    return Quaternion(*_scalar.slerp(q0, q1, t, shortest=shortest))


skew_matrix = _scalar.skew_matrix
so3_left_jacobian = _scalar.so3_left_jacobian
so3_right_jacobian = _scalar.so3_right_jacobian
so3_left_jacobian_inverse = _scalar.so3_left_jacobian_inverse
so3_right_jacobian_inverse = _scalar.so3_right_jacobian_inverse


def integrate_angular_velocity(q: _Iterable[_FloatT], omega: _Iterable[_FloatT], dt: _FloatLike,
                               frame: str = "body") -> Quaternion:
    """Integrate constant body- or world-frame angular velocity exactly."""
    return Quaternion(*_scalar.integrate_angular_velocity(q, omega, dt, frame=frame))



class AxisAngle(_NamedTuple):
    """Scalar-first axis followed by the angle in radians; construction is unchecked."""

    ax: float
    ay: float
    az: float
    angle: float


class RotVec(_NamedTuple):
    """Rotation vector: axis times angle in radians; construction is unchecked."""

    x: float
    y: float
    z: float


def from_axis_angle(a: _Iterable[_FloatT]) -> Quaternion:
    """Convert a nonzero axis and radians to a canonical unit quaternion."""
    x, y, z, angle = _scalar._components(a, 4, "axis-angle")
    return Quaternion(*_scalar._from_unit_axis(_scalar._axis((x, y, z)), angle))


def to_axis_angle(q: _Iterable[_FloatT]) -> AxisAngle:
    """Extract canonical axis and radians from a finite nonzero quaternion."""
    axis, angle = _scalar._axis_angle_from_q(q)
    return AxisAngle(*axis, angle)


def from_rotvec(r: _Iterable[_FloatT]) -> Quaternion:
    """Convert a rotation vector in radians to a canonical unit quaternion."""
    xyz = _scalar._vector(r)
    if max(abs(v) for v in xyz) == 0.0:
        return Quaternion(1.0, 0.0, 0.0, 0.0)
    magnitude = _hypot(*xyz)
    if not _isfinite(magnitude):
        raise OverflowError("rotation-vector norm is too large for a float")
    return Quaternion(*_scalar._from_unit_axis(_scalar._axis(xyz), magnitude))


def to_rotvec(q: _Iterable[_FloatT]) -> RotVec:
    """Extract the canonical rotation vector in radians."""
    return RotVec(*_scalar._rotvec_from_q(q))


def exp(q: _Iterable[_FloatT]) -> Quaternion:
    """Return the algebraic quaternion exponential as a named value."""
    return Quaternion(*_scalar.exp(q))


def log(q: _Iterable[_FloatT]) -> Quaternion:
    """Return the principal algebraic quaternion logarithm as a named value."""
    return Quaternion(*_scalar.log(q))


def sin(q: _Iterable[_FloatT]) -> Quaternion:
    """Return the algebraic quaternion sine as a named value."""
    return Quaternion(*_scalar.sin(q))


def cos(q: _Iterable[_FloatT]) -> Quaternion:
    """Return the algebraic quaternion cosine as a named value."""
    return Quaternion(*_scalar.cos(q))


def from_rotation_vector(r: _Iterable[_FloatT]) -> Quaternion:
    """Convert a physical rotation vector in radians to a quaternion."""
    return from_rotvec(r)


def to_rotation_vector(q: _Iterable[_FloatT]) -> RotVec:
    """Extract a quaternion's canonical physical rotation vector in radians."""
    return to_rotvec(q)


def tan(q: _Iterable[_FloatT]) -> Quaternion:
    """Return the algebraic quaternion tangent ``sin(q) / cos(q)``."""
    return Quaternion(*_scalar.tan(q))


dot = _scalar.dot
norm_squared = _scalar.norm_squared


def right_divide(lhs: _Iterable[_FloatT], rhs: _Iterable[_FloatT]) -> Quaternion:
    """Return the right quotient ``lhs * inverse(rhs)``."""
    return Quaternion(*_scalar.right_divide(lhs, rhs))


def left_divide(lhs: _Iterable[_FloatT], rhs: _Iterable[_FloatT]) -> Quaternion:
    """Return the left quotient ``inverse(lhs) * rhs``."""
    return Quaternion(*_scalar.left_divide(lhs, rhs))


rotation_distance = _scalar.rotation_distance
rotations_equivalent = _scalar.rotations_equivalent


def canonicalize(q: _Iterable[_FloatT]) -> Quaternion:
    """Choose a deterministic sign while preserving the quaternion magnitude."""
    return Quaternion(*_scalar.canonicalize(q))


def from_rotation_matrix(matrix: _Iterable[_Iterable[_FloatT]], atol: _FloatLike = 1e-8) -> Quaternion:
    """Convert a proper active 3x3 rotation matrix to a canonical unit q.

Orthogonality and determinant +1 are checked within the absolute tolerance."""
    return Quaternion(*_scalar.from_rotation_matrix(matrix, atol))


def from_two_vectors(source: _Iterable[_FloatT], target: _Iterable[_FloatT]) -> Quaternion:
    """Return the shortest active rotation mapping ``source`` onto ``target``.

Inputs must be nonzero. For antiparallel vectors, the half-turn axis is
chosen deterministically by crossing the source with its least-aligned
coordinate axis."""
    return Quaternion(*_scalar.from_two_vectors(source, target))


# Extended algebra, attitude, statistics, and conversion scalars.
def asin(q: _Iterable[_FloatT]) -> Quaternion:
    """Return the principal quaternion arcsine."""
    return Quaternion(*_scalar.asin(q))


def acos(q: _Iterable[_FloatT]) -> Quaternion:
    """Return the principal quaternion arccosine."""
    return Quaternion(*_scalar.acos(q))


def atan(q: _Iterable[_FloatT]) -> Quaternion:
    """Return the principal quaternion arctangent."""
    return Quaternion(*_scalar.atan(q))


def asinh(q: _Iterable[_FloatT]) -> Quaternion:
    """Return the principal inverse hyperbolic sine."""
    return Quaternion(*_scalar.asinh(q))


def acosh(q: _Iterable[_FloatT]) -> Quaternion:
    """Return the principal inverse hyperbolic cosine."""
    return Quaternion(*_scalar.acosh(q))


def atanh(q: _Iterable[_FloatT]) -> Quaternion:
    """Return the principal inverse hyperbolic tangent."""
    return Quaternion(*_scalar.atanh(q))


def expm1(q: _Iterable[_FloatT]) -> Quaternion:
    """Return exp(q) - 1 with a stable small-argument path."""
    return Quaternion(*_scalar.expm1(q))


def log1p(q: _Iterable[_FloatT]) -> Quaternion:
    """Return log(1 + q) with a stable small-argument path."""
    return Quaternion(*_scalar.log1p(q))


def log2(q: _Iterable[_FloatT]) -> Quaternion:
    """Return the principal logarithm to base two."""
    return Quaternion(*_scalar.log2(q))


def log10(q: _Iterable[_FloatT]) -> Quaternion:
    """Return the principal logarithm to base ten."""
    return Quaternion(*_scalar.log10(q))


def power_quaternion(q: _Iterable[_FloatT], exponent: _Iterable[_FloatT]) -> Quaternion:
    """Raise q to a quaternion exponent using exp(exponent * log(q))."""
    return Quaternion(*_scalar.power_quaternion(q, exponent))


def commutator(lhs: _Iterable[_FloatT], rhs: _Iterable[_FloatT]) -> Quaternion:
    """Return lhs*rhs - rhs*lhs."""
    return Quaternion(*_scalar.commutator(lhs, rhs))


scalar_part = _scalar.scalar_part


def vector_part(q: _Iterable[_FloatT]) -> RotVec:
    """Return the three vector coefficients."""
    return RotVec(*_scalar.vector_part(q))


def quaternion_derivative(q: _Iterable[_FloatT], omega: _Iterable[_FloatT],
                          frame: str = "body") -> Quaternion:
    """Return dq/dt for angular velocity in radians per second."""
    return Quaternion(*_scalar.quaternion_derivative(q, omega, frame))


def integrate_angular_velocity_samples(
    q: _Iterable[_FloatT], omegas: _Iterable[_Iterable[_FloatT]], times: _Iterable[_FloatT],
    frame: str = "body", method: str = "midpoint",
) -> Quaternion:
    """Integrate timestamped angular-rate samples to a final attitude."""
    return Quaternion(*_scalar.integrate_angular_velocity_samples(q, omegas, times, frame, method))


def boxplus(q: _Iterable[_FloatT], delta: _Iterable[_FloatT], frame: str = "body") -> Quaternion:
    """Apply a local radians increment in the body or world frame."""
    return Quaternion(*_scalar.boxplus(q, delta, frame))


def boxminus(q: _Iterable[_FloatT], reference: _Iterable[_FloatT],
             frame: str = "body") -> RotVec:
    """Return the local radians increment from reference to q."""
    return RotVec(*_scalar.boxminus(q, reference, frame))


def nlerp(q0: _Iterable[_FloatT], q1: _Iterable[_FloatT], t: _FloatLike,
          shortest: bool = True) -> Quaternion:
    """Interpolate rotations by normalized linear blending."""
    return Quaternion(*_scalar.nlerp(q0, q1, t, shortest))


def squad(q0: _Iterable[_FloatT], q1: _Iterable[_FloatT], a: _Iterable[_FloatT],
          b: _Iterable[_FloatT], t: _FloatLike) -> Quaternion:
    """Evaluate spherical quadrangle interpolation."""
    return Quaternion(*_scalar.squad(q0, q1, a, b, t))


def align_sign(q: _Iterable[_FloatT], reference: _Iterable[_FloatT]) -> Quaternion:
    """Choose q's sign to be closest to reference."""
    return Quaternion(*_scalar.align_sign(q, reference))


def make_sign_continuous(quaternions: _Iterable[_Iterable[_FloatT]]) -> tuple[Quaternion, ...]:
    """Choose consecutive signs so adjacent coefficient dots are nonnegative."""
    return tuple(Quaternion(*q) for q in _scalar.make_sign_continuous(quaternions))


def from_euler(angles: _Iterable[_FloatT], sequence: str = "xyz", *,
               degrees: bool = False) -> Quaternion:
    """Construct a rotation from angles and an Euler axis sequence."""
    return Quaternion(*_scalar.from_euler(angles, sequence, degrees=degrees))


def to_euler(q: _Iterable[_FloatT], sequence: str = "xyz",
             gimbal_tolerance: _FloatLike = 1e-12, *,
             degrees: bool = False) -> RotVec:
    """Extract principal angles in the requested Euler sequence."""
    return RotVec(*_scalar.to_euler(q, sequence, degrees=degrees,
                                   gimbal_tolerance=gimbal_tolerance))


def to_euler_with_status(q: _Iterable[_FloatT], sequence: str = "xyz", *,
                         degrees: bool = False,
                         gimbal_tolerance: _FloatLike = 1e-12) -> EulerResult:
    result = _scalar.to_euler_with_status(q, sequence, degrees=degrees,
                                        gimbal_tolerance=gimbal_tolerance)
    return EulerResult(RotVec(*result.angles), result.gimbal_lock)


def from_mrp(sigma: _Iterable[_FloatT]) -> Quaternion:
    """Convert modified Rodrigues parameters to a unit rotation."""
    return Quaternion(*_scalar.from_mrp(sigma))


def to_mrp(q: _Iterable[_FloatT]) -> RotVec:
    """Convert a rotation to principal modified Rodrigues parameters."""
    return RotVec(*_scalar.to_mrp(q))


def swing_twist(q: _Iterable[_FloatT], axis: _Iterable[_FloatT]) -> tuple[Quaternion, Quaternion]:
    """Return the swing and twist factors with q = swing * twist."""
    swing, twist = _scalar.swing_twist(q, axis)
    return Quaternion(*swing), Quaternion(*twist)


def rotation_mean(quaternions: _Iterable[_Iterable[_FloatT]],
                  weights: _Iterable[_FloatT] | None = None, method: str = "markley",
                  tolerance: _FloatLike = 1e-12, max_iterations: int = 100) -> Quaternion:
    """Compute a weighted Markley or intrinsic rotation mean."""
    return Quaternion(*_scalar.rotation_mean(quaternions, weights, method, tolerance, max_iterations))


rotation_covariance = _scalar.rotation_covariance


def align_vectors(source: _Iterable[_Iterable[_FloatT]], target: _Iterable[_Iterable[_FloatT]],
                  weights: _Iterable[_FloatT] | None = None) -> Quaternion:
    """Solve weighted attitude alignment from vector correspondences."""
    return Quaternion(*_scalar.align_vectors(source, target, weights))


def random_quaternion(rng: object | None = None) -> Quaternion:
    """Draw a uniform unit quaternion from S3."""
    return Quaternion(*_scalar.random_quaternion(rng))


def random_rotation(rng: object | None = None) -> Quaternion:
    """Draw a uniform random SO(3) attitude."""
    return Quaternion(*_scalar.random_rotation(rng))


to_homogeneous_matrix = _scalar.to_homogeneous_matrix


def from_homogeneous_matrix(
    matrix: _Iterable[_Iterable[_FloatT]], atol: _FloatLike = 1e-8
) -> Quaternion:
    """Validate a rigid 4x4 matrix and return its rotation."""
    return Quaternion(*_scalar.from_homogeneous_matrix(matrix, atol))


so3_adjoint = _scalar.so3_adjoint


__all__ = [
    "AxisAngle",
    "EulerResult",
    "Quaternion",
    "RotVec",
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
