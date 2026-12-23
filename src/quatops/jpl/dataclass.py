"""JPL scalar-last quaternions with named, immutable fields.

Algebra uses a negative cross product and active right-handed rotations.
Constructors retain input without validation; functions validate finite values.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from math import hypot, isfinite
from typing import Optional, SupportsFloat

from .._scalar_core import (
    _axis,
    _checked,
    _components,
    _divide_components,
    _nonzero_scale,
    _real_scalar,
    _scaled,
    _vector,
)
from ..typing import EulerResult, FloatT
from . import scalar
from .scalar import (
    _axis_angle_from_q,
    _from_unit_axis,
    _quaternion,
    _rotvec_from_q,
    dot,
    norm_squared,
    rotate,
    rotation_covariance,
    rotation_distance,
    rotations_equivalent,
    scalar_part,
    skew_matrix,
    so3_adjoint,
    so3_left_jacobian,
    so3_left_jacobian_inverse,
    so3_right_jacobian,
    so3_right_jacobian_inverse,
    to_homogeneous_matrix,
    to_left_matrix,
    to_right_matrix,
    to_rotation_matrix,
)

__all__ = [
    "AxisAngle", "EulerResult", "Quaternion", "RotVec", "acos", "acosh", "add", "align_sign",
    "align_vectors", "asin", "asinh", "atan", "atanh", "boxminus", "boxplus", "canonicalize",
    "commutator", "conjugate", "cos", "cosh", "divide", "dot", "exp", "expm1",
    "from_axis_angle", "from_euler", "from_hamilton", "from_homogeneous_matrix", "from_mrp",
    "from_rotation_matrix", "from_rotation_vector", "from_rotvec", "from_two_vectors",
    "from_wxyz", "from_xyzw", "integrate_angular_velocity",
    "integrate_angular_velocity_samples", "inverse", "left_divide", "log", "log1p", "log2",
    "log10", "make_sign_continuous", "multiply", "negate", "nlerp", "norm", "norm_squared",
    "normalize", "pow_real", "power", "power_quaternion", "quaternion_derivative",
    "random_quaternion", "random_rotation", "right_divide", "rotate", "rotation_covariance",
    "rotation_distance", "rotation_mean", "rotations_equivalent", "scalar_part", "scale",
    "sin", "sinh", "skew_matrix", "slerp", "so3_adjoint", "so3_left_jacobian",
    "so3_left_jacobian_inverse", "so3_right_jacobian", "so3_right_jacobian_inverse", "sqrt",
    "squad", "subtract", "swing_twist", "tan", "tanh", "to_axis_angle", "to_euler",
    "to_euler_with_status", "to_hamilton", "to_homogeneous_matrix", "to_left_matrix",
    "to_mrp", "to_right_matrix", "to_rotation_matrix", "to_rotation_vector", "to_rotvec",
    "to_wxyz", "to_xyzw", "vector_part",
]


@dataclass(frozen=True)
class Quaternion:
    """Immutable slotted Quaternion values; construction is unchecked."""

    __slots__ = ('w', 'x', 'y', 'z')
    x: float
    y: float
    z: float
    w: float

    def __iter__(self) -> Iterator[float]:
        """Yield quaternion coefficients in xyzw order."""
        return iter((self.x, self.y, self.z, self.w))


@dataclass(frozen=True)
class AxisAngle:
    """Immutable slotted AxisAngle values; construction is unchecked."""

    __slots__ = ('angle', 'ax', 'ay', 'az')
    ax: float
    ay: float
    az: float
    angle: float

    def __iter__(self) -> Iterator[float]:
        """Yield the axis components followed by the angle."""
        return iter((self.ax, self.ay, self.az, self.angle))


@dataclass(frozen=True)
class RotVec:
    """Immutable slotted RotVec values; construction is unchecked."""

    __slots__ = ('x', 'y', 'z')
    x: float
    y: float
    z: float

    def __iter__(self) -> Iterator[float]:
        """Yield rotation vector components in xyz order."""
        return iter((self.x, self.y, self.z))


def from_xyzw(q: Iterable[FloatT]) -> Quaternion:
    """Validate scalar-last layout without changing convention."""
    components = _quaternion(q)
    # Constructors accept unchecked fields. Reuse only after validation and
    # only when no conversion to built-in floats was necessary.
    if type(q) is Quaternion and all(type(value) is float for value in q):
        return q
    return Quaternion(*components)


def to_xyzw(q: Iterable[FloatT]) -> tuple[float, float, float, float]:
    """Return scalar-last components in a plain tuple."""
    return _quaternion(q)


def from_wxyz(q: Iterable[FloatT]) -> Quaternion:
    """Reorder scalar-first components to JPL scalar-last layout.

    See Solà (2017), Eqs. 1–8.
    """
    w, x, y, z = _quaternion(q)
    return Quaternion(x, y, z, w)


def to_wxyz(q: Iterable[FloatT]) -> tuple[float, float, float, float]:
    """Reorder to scalar-first without changing convention.

    See Solà (2017), Eqs. 1–8.
    """
    x, y, z, w = _quaternion(q)
    return w, x, y, z


def from_hamilton(q: Iterable[FloatT]) -> Quaternion:
    """Convert Hamilton wxyz to JPL xyzw without normalization.

    See Solà (2017), Eq. 146 for fixed direction.
    Solà (2017), Eq. 156 also reverses the map direction.
    See NAIF qxq_c for the engineering-to-SPICE coefficient convention.
    """
    w, x, y, z = _quaternion(q)
    return Quaternion(-x, -y, -z, w)


def to_hamilton(q: Iterable[FloatT]) -> tuple[float, float, float, float]:
    """Convert JPL xyzw to Hamilton wxyz without normalization.

    See Solà (2017), Eq. 146 for fixed direction.
    Solà (2017), Eq. 156 also reverses the map direction.
    See NAIF qxq_c for the engineering-to-SPICE coefficient convention.
    """
    x, y, z, w = _quaternion(q)
    return w, -x, -y, -z


def conjugate(q: Iterable[FloatT]) -> Quaternion:
    """Return the conjugate, preserving magnitude.

    See Solà (2017), Eqs. 23–25.
    """
    x, y, z, w = _quaternion(q)
    return Quaternion(-x, -y, -z, w)


def add(lhs: Iterable[FloatT], rhs: Iterable[FloatT]) -> Quaternion:
    """Add JPL components and return a dataclass Quaternion.

    See Solà (2017), Eqs. 9–11.
    """
    x, y, z, w = _quaternion(lhs)
    a, b, c, d = _quaternion(rhs)
    return Quaternion(*_checked((x + a, y + b, z + c, w + d)))


def subtract(lhs: Iterable[FloatT], rhs: Iterable[FloatT]) -> Quaternion:
    """Subtract JPL components and return a dataclass Quaternion."""
    x, y, z, w = _quaternion(lhs)
    a, b, c, d = _quaternion(rhs)
    return Quaternion(*_checked((x - a, y - b, z - c, w - d)))


def negate(q: Iterable[FloatT]) -> Quaternion:
    """Negate every component and return a dataclass Quaternion."""
    x, y, z, w = _quaternion(q)
    return Quaternion(-x, -y, -z, -w)


def scale(q: Iterable[FloatT], factor: SupportsFloat) -> Quaternion:
    """Scale every JPL component by a finite real number."""
    value = _real_scalar(factor, "factor")
    x, y, z, w = _quaternion(q)
    return Quaternion(*_checked((value*x, value*y, value*z, value*w)))


def multiply(lhs: Iterable[FloatT], rhs: Iterable[FloatT]) -> Quaternion:
    """Return the negative-cross JPL product; ``rhs`` acts first.

    See Solà (2017), Eqs. 144–145 and Sommer et al. (2018), Eq. 2.
    For the scalar-last product matrix see Trawny and Roumeliotis (2005), Eq. 9.
    """
    x, y, z, w = _quaternion(lhs)
    a, b, c, d = _quaternion(rhs)
    values = (
        w*a + x*d - y*c + z*b,
        w*b + y*d - z*a + x*c,
        w*c + z*d - x*b + y*a,
        w*d - x*a - y*b - z*c,
    )
    return Quaternion(*_checked(values))


def norm(q: Iterable[FloatT]) -> float:
    """Return Euclidean norm.

    See Solà (2017), Eqs. 26–27.
    """
    value = hypot(*_quaternion(q))
    if not isfinite(value):
        raise OverflowError("quaternion norm is too large for a float")
    return value


def normalize(q: Iterable[FloatT]) -> Quaternion:
    """Return a unit quaternion, rejecting zero.

    See Solà (2017), Eq. 31.
    """
    p = _scaled(_quaternion(q))
    length = hypot(*p)
    return Quaternion(*(value / length for value in p))


def inverse(q: Iterable[FloatT]) -> Quaternion:
    """Return the multiplicative inverse, rejecting zero.

    See Solà (2017), Eqs. 28–30.
    """
    components = _quaternion(q)
    scale = _nonzero_scale(components)
    p = _divide_components(components, scale)
    den = sum(value * value for value in p)
    x, y, z, w = p
    out = ((-x / den) / scale, (-y / den) / scale,
           (-z / den) / scale, (w / den) / scale)
    return Quaternion(*_checked(out))


def divide(lhs: Iterable[FloatT], rhs: Iterable[FloatT]) -> Quaternion:
    """Return the right quotient ``lhs * inverse(rhs)`` in JPL algebra."""
    return Quaternion(*scalar.divide(lhs, rhs))


def sinh(q: Iterable[FloatT]) -> Quaternion:
    """Return JPL quaternion hyperbolic sine."""
    return Quaternion(*scalar.sinh(q))


def cosh(q: Iterable[FloatT]) -> Quaternion:
    """Return JPL quaternion hyperbolic cosine."""
    return Quaternion(*scalar.cosh(q))


def tanh(q: Iterable[FloatT]) -> Quaternion:
    """Return JPL quaternion hyperbolic tangent."""
    return Quaternion(*scalar.tanh(q))


def power(q: Iterable[FloatT], exponent: SupportsFloat) -> Quaternion:
    """Raise a JPL quaternion to an integer or principal real power.

    See Solà (2017), Eqs. 52–53.
    """
    return Quaternion(*scalar.power(q, exponent))


def pow_real(q: Iterable[FloatT], exponent: SupportsFloat) -> Quaternion:
    """Raise a JPL quaternion to a principal real power.

    See Solà (2017), Eqs. 52–53.
    """
    return Quaternion(*scalar.pow_real(q, exponent))


def sqrt(q: Iterable[FloatT]) -> Quaternion:
    """Return the principal square root of a JPL quaternion."""
    return Quaternion(*scalar.sqrt(q))


def slerp(q0: Iterable[FloatT], q1: Iterable[FloatT], t: SupportsFloat,
          shortest: bool = True) -> Quaternion:
    """Interpolate JPL attitudes by shortest-path spherical interpolation.

    See Solà (2017), Eqs. 124–135.
    """
    return Quaternion(*scalar.slerp(q0, q1, t, shortest=shortest))


def integrate_angular_velocity(q: Iterable[FloatT], omega: Iterable[FloatT], dt: SupportsFloat,
                               frame: str = "body") -> Quaternion:
    """Integrate JPL attitude using the specified angular-velocity frame.

    See Solà (2017), Eq. 215.
    """
    return Quaternion(*scalar.integrate_angular_velocity(q, omega, dt, frame=frame))


def from_axis_angle(a: Iterable[FloatT]) -> Quaternion:
    """Normalize a nonzero axis and convert physical radians to JPL."""
    x, y, z, angle = _components(a, 4, "axis-angle")
    return Quaternion(*_from_unit_axis(_axis((x, y, z)), angle))


def to_axis_angle(q: Iterable[FloatT]) -> AxisAngle:
    """Return canonical physical axis and principal radians."""
    rotation = _axis_angle_from_q(q)
    return AxisAngle(*rotation.axis, rotation.angle)


def from_rotvec(r: Iterable[FloatT]) -> Quaternion:
    """Convert a physical rotation vector in radians to JPL.

    See Solà (2017), Eqs. 97–98.
    """
    v = _vector(r)
    if max(abs(value) for value in v) == 0:
        return Quaternion(0.0, 0.0, 0.0, 1.0)
    length = hypot(*v)
    if not isfinite(length):
        raise OverflowError("rotation-vector norm is too large for a float")
    return Quaternion(*_from_unit_axis(_axis(v), length))


def to_rotvec(q: Iterable[FloatT]) -> RotVec:
    """Extract the canonical physical rotation vector in radians.

    See Solà (2017), Eqs. 102–104.
    """
    return RotVec(*_rotvec_from_q(q))


def exp(q: Iterable[FloatT]) -> Quaternion:
    """Return the algebraic quaternion exponential as a JPL value.

    See Solà (2017), Eqs. 45–46.
    """
    return Quaternion(*scalar.exp(q))


def log(q: Iterable[FloatT]) -> Quaternion:
    """Return the principal algebraic quaternion logarithm as a JPL value.

    See Solà (2017), Eq. 51.
    """
    return Quaternion(*scalar.log(q))


def sin(q: Iterable[FloatT]) -> Quaternion:
    """Return the algebraic quaternion sine as a JPL value."""
    return Quaternion(*scalar.sin(q))


def cos(q: Iterable[FloatT]) -> Quaternion:
    """Return the algebraic quaternion cosine as a JPL value."""
    return Quaternion(*scalar.cos(q))


def from_rotation_vector(r: Iterable[FloatT]) -> Quaternion:
    """Convert a physical rotation vector in radians to canonical JPL."""
    return from_rotvec(r)


def to_rotation_vector(q: Iterable[FloatT]) -> RotVec:
    """Extract the canonical physical rotation vector from a JPL value."""
    return to_rotvec(q)


def tan(q: Iterable[FloatT]) -> Quaternion:
    """Return the algebraic quaternion tangent ``sin(q) / cos(q)``."""
    return Quaternion(*scalar.tan(q))


def right_divide(lhs: Iterable[FloatT], rhs: Iterable[FloatT]) -> Quaternion:
    """Return the right quotient ``lhs * inverse(rhs)``."""
    return Quaternion(*scalar.right_divide(lhs, rhs))


def left_divide(lhs: Iterable[FloatT], rhs: Iterable[FloatT]) -> Quaternion:
    """Return the left quotient ``inverse(lhs) * rhs``."""
    return Quaternion(*scalar.left_divide(lhs, rhs))


def canonicalize(q: Iterable[FloatT]) -> Quaternion:
    """Choose a deterministic sign while preserving the quaternion magnitude."""
    return Quaternion(*scalar.canonicalize(q))


def from_rotation_matrix(matrix: Iterable[Iterable[FloatT]], atol: SupportsFloat = 1e-8) -> Quaternion:
    """Convert a proper active 3x3 rotation matrix to a canonical unit q.

    Orthogonality and determinant +1 are checked within the absolute tolerance.

    For the rotation constraints see Solà (2017), Eqs. 58–62.
    """
    return Quaternion(*scalar.from_rotation_matrix(matrix, atol))


def from_two_vectors(source: Iterable[FloatT], target: Iterable[FloatT]) -> Quaternion:
    """Return the shortest active rotation mapping ``source`` onto ``target``.

    Inputs must be nonzero. For antiparallel vectors, the half-turn axis is
    chosen deterministically by crossing the source with its least-aligned
    coordinate axis.
    """
    return Quaternion(*scalar.from_two_vectors(source, target))


# Extended algebra, attitude, statistics, and conversion scalars.
def asin(q: Iterable[FloatT]) -> Quaternion:
    """Return the principal quaternion arcsine."""
    return Quaternion(*scalar.asin(q))


def acos(q: Iterable[FloatT]) -> Quaternion:
    """Return the principal quaternion arccosine."""
    return Quaternion(*scalar.acos(q))


def atan(q: Iterable[FloatT]) -> Quaternion:
    """Return the principal quaternion arctangent."""
    return Quaternion(*scalar.atan(q))


def asinh(q: Iterable[FloatT]) -> Quaternion:
    """Return the principal inverse hyperbolic sine."""
    return Quaternion(*scalar.asinh(q))


def acosh(q: Iterable[FloatT]) -> Quaternion:
    """Return the principal inverse hyperbolic cosine."""
    return Quaternion(*scalar.acosh(q))


def atanh(q: Iterable[FloatT]) -> Quaternion:
    """Return the principal inverse hyperbolic tangent."""
    return Quaternion(*scalar.atanh(q))


def expm1(q: Iterable[FloatT]) -> Quaternion:
    """Return exp(q) - 1 with a stable small-argument path."""
    return Quaternion(*scalar.expm1(q))


def log1p(q: Iterable[FloatT]) -> Quaternion:
    """Return log(1 + q) with a stable small-argument path."""
    return Quaternion(*scalar.log1p(q))


def log2(q: Iterable[FloatT]) -> Quaternion:
    """Return the principal logarithm to base two."""
    return Quaternion(*scalar.log2(q))


def log10(q: Iterable[FloatT]) -> Quaternion:
    """Return the principal logarithm to base ten."""
    return Quaternion(*scalar.log10(q))


def power_quaternion(q: Iterable[FloatT], exponent: Iterable[FloatT]) -> Quaternion:
    """Raise q to a quaternion exponent using exp(exponent * log(q))."""
    return Quaternion(*scalar.power_quaternion(q, exponent))


def commutator(lhs: Iterable[FloatT], rhs: Iterable[FloatT]) -> Quaternion:
    """Return lhs*rhs - rhs*lhs.

    See Solà (2017), Eqs. 32–33.
    """
    return Quaternion(*scalar.commutator(lhs, rhs))


def vector_part(q: Iterable[FloatT]) -> RotVec:
    """Return the three vector coefficients.

    See Solà (2017), Eqs. 1–8.
    """
    return RotVec(*scalar.vector_part(q))


def quaternion_derivative(q: Iterable[FloatT], omega: Iterable[FloatT],
                          frame: str = "body") -> Quaternion:
    """Return dq/dt for angular velocity in radians per second.

    See Solà (2017), Eqs. 196–199.
    """
    return Quaternion(*scalar.quaternion_derivative(q, omega, frame))


def integrate_angular_velocity_samples(
    q: Iterable[FloatT], omegas: Iterable[Iterable[FloatT]], times: Iterable[FloatT],
    frame: str = "body", method: str = "midpoint",
) -> Quaternion:
    """Integrate timestamped angular-rate samples to a final attitude.

    See Solà (2017), Eqs. 218–219.
    """
    return Quaternion(*scalar.integrate_angular_velocity_samples(q, omegas, times, frame, method))


def boxplus(q: Iterable[FloatT], delta: Iterable[FloatT], frame: str = "body") -> Quaternion:
    """Apply a local radians increment in the body or world frame.

    See Solà (2017), Eqs. 157–162.
    """
    return Quaternion(*scalar.boxplus(q, delta, frame))


def boxminus(q: Iterable[FloatT], reference: Iterable[FloatT],
             frame: str = "body") -> RotVec:
    """Return the local radians increment from reference to q.

    See Solà (2017), Eqs. 157–162.
    """
    return RotVec(*scalar.boxminus(q, reference, frame))


def nlerp(q0: Iterable[FloatT], q1: Iterable[FloatT], t: SupportsFloat,
          shortest: bool = True) -> Quaternion:
    """Interpolate rotations by normalized linear blending."""
    return Quaternion(*scalar.nlerp(q0, q1, t, shortest))


def squad(q0: Iterable[FloatT], q1: Iterable[FloatT], a: Iterable[FloatT],
          b: Iterable[FloatT], t: SupportsFloat) -> Quaternion:
    """Evaluate spherical quadrangle interpolation."""
    return Quaternion(*scalar.squad(q0, q1, a, b, t))


def align_sign(q: Iterable[FloatT], reference: Iterable[FloatT]) -> Quaternion:
    """Choose q's sign to be closest to reference."""
    return Quaternion(*scalar.align_sign(q, reference))


def make_sign_continuous(quaternions: Iterable[Iterable[FloatT]]) -> tuple[Quaternion, ...]:
    """Choose consecutive signs so adjacent coefficient dots are nonnegative."""
    return tuple(Quaternion(*q) for q in scalar.make_sign_continuous(quaternions))


def from_euler(angles: Iterable[FloatT], sequence: str = "xyz", *,
               degrees: bool = False) -> Quaternion:
    """Construct a rotation from angles and an Euler axis sequence."""
    return Quaternion(*scalar.from_euler(angles, sequence, degrees=degrees))


def to_euler(q: Iterable[FloatT], sequence: str = "xyz",
             gimbal_tolerance: SupportsFloat = 1e-12, *,
             degrees: bool = False) -> RotVec:
    """Extract principal angles in the requested Euler sequence."""
    return RotVec(*scalar.to_euler(q, sequence, degrees=degrees,
                               gimbal_tolerance=gimbal_tolerance))


def to_euler_with_status(q: Iterable[FloatT], sequence: str = "xyz", *,
                         degrees: bool = False,
                         gimbal_tolerance: SupportsFloat = 1e-12) -> EulerResult:
    """Return principal Euler angles and the gimbal-lock flag."""
    result = scalar.to_euler_with_status(q, sequence, degrees=degrees,
                                    gimbal_tolerance=gimbal_tolerance)
    return EulerResult(RotVec(*result.angles), result.gimbal_lock)


def from_mrp(sigma: Iterable[FloatT]) -> Quaternion:
    """Convert modified Rodrigues parameters to a unit rotation."""
    return Quaternion(*scalar.from_mrp(sigma))


def to_mrp(q: Iterable[FloatT]) -> RotVec:
    """Convert a rotation to principal modified Rodrigues parameters."""
    return RotVec(*scalar.to_mrp(q))


def swing_twist(q: Iterable[FloatT], axis: Iterable[FloatT]) -> tuple[Quaternion, Quaternion]:
    """Return the swing and twist factors with q = swing * twist."""
    swing, twist = scalar.swing_twist(q, axis)
    return Quaternion(*swing), Quaternion(*twist)


def rotation_mean(quaternions: Iterable[Iterable[FloatT]],
                  weights: Optional[Iterable[FloatT]] = None, method: str = "markley",
                  tolerance: SupportsFloat = 1e-12, max_iterations: int = 100) -> Quaternion:
    """Compute a weighted Markley or intrinsic rotation mean."""
    return Quaternion(*scalar.rotation_mean(quaternions, weights, method, tolerance, max_iterations))


def align_vectors(source: Iterable[Iterable[FloatT]], target: Iterable[Iterable[FloatT]],
                  weights: Optional[Iterable[FloatT]] = None) -> Quaternion:
    """Solve weighted attitude alignment from vector correspondences."""
    return Quaternion(*scalar.align_vectors(source, target, weights))


def random_quaternion(rng: Optional[object] = None) -> Quaternion:
    """Draw a uniform unit quaternion from S3."""
    return Quaternion(*scalar.random_quaternion(rng))


def random_rotation(rng: Optional[object] = None) -> Quaternion:
    """Draw a uniform random SO(3) attitude."""
    return Quaternion(*scalar.random_rotation(rng))


def from_homogeneous_matrix(
    matrix: Iterable[Iterable[FloatT]], atol: SupportsFloat = 1e-8
) -> Quaternion:
    """Validate a rigid 4x4 matrix and return its rotation."""
    return Quaternion(*scalar.from_homogeneous_matrix(matrix, atol))
