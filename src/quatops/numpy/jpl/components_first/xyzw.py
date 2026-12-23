"""JPL NumPy API with leading component axis ``(4, ...)``.

Each quaternion stores its scalar coefficient last, in ``xyzw`` order.
"""

from ..._component_first import adapt
from .. import xyzw

__all__ = [
    "acos", "acosh", "add", "align_sign", "align_vectors", "asin", "asinh", "atan", "atanh",
    "boxminus", "boxplus", "canonicalize", "commutator", "conjugate", "cos", "cosh", "divide",
    "dot", "exp", "expm1", "from_axis_angle", "from_euler", "from_hamilton",
    "from_homogeneous_matrix", "from_mrp", "from_rotation_matrix", "from_rotation_vector",
    "from_rotvec", "from_two_vectors", "from_wxyz", "from_xyzw", "integrate_angular_velocity",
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

acos = adapt(xyzw.acos, __name__)
acosh = adapt(xyzw.acosh, __name__)
add = adapt(xyzw.add, __name__)
align_sign = adapt(xyzw.align_sign, __name__)
align_vectors = adapt(xyzw.align_vectors, __name__)
asin = adapt(xyzw.asin, __name__)
asinh = adapt(xyzw.asinh, __name__)
atan = adapt(xyzw.atan, __name__)
atanh = adapt(xyzw.atanh, __name__)
boxminus = adapt(xyzw.boxminus, __name__)
boxplus = adapt(xyzw.boxplus, __name__)
canonicalize = adapt(xyzw.canonicalize, __name__)
commutator = adapt(xyzw.commutator, __name__)
conjugate = adapt(xyzw.conjugate, __name__)
cos = adapt(xyzw.cos, __name__)
cosh = adapt(xyzw.cosh, __name__)
divide = adapt(xyzw.divide, __name__)
dot = adapt(xyzw.dot, __name__)
exp = adapt(xyzw.exp, __name__)
expm1 = adapt(xyzw.expm1, __name__)
from_axis_angle = adapt(xyzw.from_axis_angle, __name__)
from_euler = adapt(xyzw.from_euler, __name__)
from_hamilton = adapt(xyzw.from_hamilton, __name__)
from_homogeneous_matrix = adapt(xyzw.from_homogeneous_matrix, __name__)
from_mrp = adapt(xyzw.from_mrp, __name__)
from_rotation_matrix = adapt(xyzw.from_rotation_matrix, __name__)
from_rotation_vector = adapt(xyzw.from_rotation_vector, __name__)
from_rotvec = adapt(xyzw.from_rotvec, __name__)
from_two_vectors = adapt(xyzw.from_two_vectors, __name__)
from_wxyz = adapt(xyzw.from_wxyz, __name__)
from_xyzw = adapt(xyzw.from_xyzw, __name__)
integrate_angular_velocity = adapt(xyzw.integrate_angular_velocity, __name__)
integrate_angular_velocity_samples = adapt(xyzw.integrate_angular_velocity_samples, __name__)
inverse = adapt(xyzw.inverse, __name__)
left_divide = adapt(xyzw.left_divide, __name__)
log = adapt(xyzw.log, __name__)
log10 = adapt(xyzw.log10, __name__)
log1p = adapt(xyzw.log1p, __name__)
log2 = adapt(xyzw.log2, __name__)
make_sign_continuous = adapt(xyzw.make_sign_continuous, __name__)
multiply = adapt(xyzw.multiply, __name__)
negate = adapt(xyzw.negate, __name__)
nlerp = adapt(xyzw.nlerp, __name__)
norm = adapt(xyzw.norm, __name__)
norm_squared = adapt(xyzw.norm_squared, __name__)
normalize = adapt(xyzw.normalize, __name__)
pow_real = adapt(xyzw.pow_real, __name__)
power = adapt(xyzw.power, __name__)
power_quaternion = adapt(xyzw.power_quaternion, __name__)
quaternion_derivative = adapt(xyzw.quaternion_derivative, __name__)
random_quaternion = adapt(xyzw.random_quaternion, __name__)
random_rotation = adapt(xyzw.random_rotation, __name__)
right_divide = adapt(xyzw.right_divide, __name__)
rotate = adapt(xyzw.rotate, __name__)
rotation_covariance = adapt(xyzw.rotation_covariance, __name__)
rotation_distance = adapt(xyzw.rotation_distance, __name__)
rotation_mean = adapt(xyzw.rotation_mean, __name__)
rotations_equivalent = adapt(xyzw.rotations_equivalent, __name__)
scalar_part = adapt(xyzw.scalar_part, __name__)
scale = adapt(xyzw.scale, __name__)
sin = adapt(xyzw.sin, __name__)
sinh = adapt(xyzw.sinh, __name__)
skew_matrix = adapt(xyzw.skew_matrix, __name__)
slerp = adapt(xyzw.slerp, __name__)
so3_adjoint = adapt(xyzw.so3_adjoint, __name__)
so3_left_jacobian = adapt(xyzw.so3_left_jacobian, __name__)
so3_left_jacobian_inverse = adapt(xyzw.so3_left_jacobian_inverse, __name__)
so3_right_jacobian = adapt(xyzw.so3_right_jacobian, __name__)
so3_right_jacobian_inverse = adapt(xyzw.so3_right_jacobian_inverse, __name__)
sqrt = adapt(xyzw.sqrt, __name__)
squad = adapt(xyzw.squad, __name__)
subtract = adapt(xyzw.subtract, __name__)
swing_twist = adapt(xyzw.swing_twist, __name__)
tan = adapt(xyzw.tan, __name__)
tanh = adapt(xyzw.tanh, __name__)
to_axis_angle = adapt(xyzw.to_axis_angle, __name__)
to_euler = adapt(xyzw.to_euler, __name__)
to_euler_with_status = adapt(xyzw.to_euler_with_status, __name__)
to_hamilton = adapt(xyzw.to_hamilton, __name__)
to_homogeneous_matrix = adapt(xyzw.to_homogeneous_matrix, __name__)
to_left_matrix = adapt(xyzw.to_left_matrix, __name__)
to_mrp = adapt(xyzw.to_mrp, __name__)
to_right_matrix = adapt(xyzw.to_right_matrix, __name__)
to_rotation_matrix = adapt(xyzw.to_rotation_matrix, __name__)
to_rotation_vector = adapt(xyzw.to_rotation_vector, __name__)
to_rotvec = adapt(xyzw.to_rotvec, __name__)
to_wxyz = adapt(xyzw.to_wxyz, __name__)
to_xyzw = adapt(xyzw.to_xyzw, __name__)
vector_part = adapt(xyzw.vector_part, __name__)
