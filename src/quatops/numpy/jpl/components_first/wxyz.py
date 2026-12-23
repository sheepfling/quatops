"""JPL NumPy API with leading component axis ``(4, ...)``.

Each quaternion stores its scalar coefficient first, in ``wxyz`` order.
"""

from ..._component_first import adapt
from .. import wxyz as _backend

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

acos = adapt(_backend.acos, __name__)
acosh = adapt(_backend.acosh, __name__)
add = adapt(_backend.add, __name__)
align_sign = adapt(_backend.align_sign, __name__)
align_vectors = adapt(_backend.align_vectors, __name__)
asin = adapt(_backend.asin, __name__)
asinh = adapt(_backend.asinh, __name__)
atan = adapt(_backend.atan, __name__)
atanh = adapt(_backend.atanh, __name__)
boxminus = adapt(_backend.boxminus, __name__)
boxplus = adapt(_backend.boxplus, __name__)
canonicalize = adapt(_backend.canonicalize, __name__)
commutator = adapt(_backend.commutator, __name__)
conjugate = adapt(_backend.conjugate, __name__)
cos = adapt(_backend.cos, __name__)
cosh = adapt(_backend.cosh, __name__)
divide = adapt(_backend.divide, __name__)
dot = adapt(_backend.dot, __name__)
exp = adapt(_backend.exp, __name__)
expm1 = adapt(_backend.expm1, __name__)
from_axis_angle = adapt(_backend.from_axis_angle, __name__)
from_euler = adapt(_backend.from_euler, __name__)
from_hamilton = adapt(_backend.from_hamilton, __name__)
from_homogeneous_matrix = adapt(_backend.from_homogeneous_matrix, __name__)
from_mrp = adapt(_backend.from_mrp, __name__)
from_rotation_matrix = adapt(_backend.from_rotation_matrix, __name__)
from_rotation_vector = adapt(_backend.from_rotation_vector, __name__)
from_rotvec = adapt(_backend.from_rotvec, __name__)
from_two_vectors = adapt(_backend.from_two_vectors, __name__)
from_wxyz = adapt(_backend.from_wxyz, __name__)
from_xyzw = adapt(_backend.from_xyzw, __name__)
integrate_angular_velocity = adapt(_backend.integrate_angular_velocity, __name__)
integrate_angular_velocity_samples = adapt(_backend.integrate_angular_velocity_samples, __name__)
inverse = adapt(_backend.inverse, __name__)
left_divide = adapt(_backend.left_divide, __name__)
log = adapt(_backend.log, __name__)
log10 = adapt(_backend.log10, __name__)
log1p = adapt(_backend.log1p, __name__)
log2 = adapt(_backend.log2, __name__)
make_sign_continuous = adapt(_backend.make_sign_continuous, __name__)
multiply = adapt(_backend.multiply, __name__)
negate = adapt(_backend.negate, __name__)
nlerp = adapt(_backend.nlerp, __name__)
norm = adapt(_backend.norm, __name__)
norm_squared = adapt(_backend.norm_squared, __name__)
normalize = adapt(_backend.normalize, __name__)
pow_real = adapt(_backend.pow_real, __name__)
power = adapt(_backend.power, __name__)
power_quaternion = adapt(_backend.power_quaternion, __name__)
quaternion_derivative = adapt(_backend.quaternion_derivative, __name__)
random_quaternion = adapt(_backend.random_quaternion, __name__)
random_rotation = adapt(_backend.random_rotation, __name__)
right_divide = adapt(_backend.right_divide, __name__)
rotate = adapt(_backend.rotate, __name__)
rotation_covariance = adapt(_backend.rotation_covariance, __name__)
rotation_distance = adapt(_backend.rotation_distance, __name__)
rotation_mean = adapt(_backend.rotation_mean, __name__)
rotations_equivalent = adapt(_backend.rotations_equivalent, __name__)
scalar_part = adapt(_backend.scalar_part, __name__)
scale = adapt(_backend.scale, __name__)
sin = adapt(_backend.sin, __name__)
sinh = adapt(_backend.sinh, __name__)
skew_matrix = adapt(_backend.skew_matrix, __name__)
slerp = adapt(_backend.slerp, __name__)
so3_adjoint = adapt(_backend.so3_adjoint, __name__)
so3_left_jacobian = adapt(_backend.so3_left_jacobian, __name__)
so3_left_jacobian_inverse = adapt(_backend.so3_left_jacobian_inverse, __name__)
so3_right_jacobian = adapt(_backend.so3_right_jacobian, __name__)
so3_right_jacobian_inverse = adapt(_backend.so3_right_jacobian_inverse, __name__)
sqrt = adapt(_backend.sqrt, __name__)
squad = adapt(_backend.squad, __name__)
subtract = adapt(_backend.subtract, __name__)
swing_twist = adapt(_backend.swing_twist, __name__)
tan = adapt(_backend.tan, __name__)
tanh = adapt(_backend.tanh, __name__)
to_axis_angle = adapt(_backend.to_axis_angle, __name__)
to_euler = adapt(_backend.to_euler, __name__)
to_euler_with_status = adapt(_backend.to_euler_with_status, __name__)
to_hamilton = adapt(_backend.to_hamilton, __name__)
to_homogeneous_matrix = adapt(_backend.to_homogeneous_matrix, __name__)
to_left_matrix = adapt(_backend.to_left_matrix, __name__)
to_mrp = adapt(_backend.to_mrp, __name__)
to_right_matrix = adapt(_backend.to_right_matrix, __name__)
to_rotation_matrix = adapt(_backend.to_rotation_matrix, __name__)
to_rotation_vector = adapt(_backend.to_rotation_vector, __name__)
to_rotvec = adapt(_backend.to_rotvec, __name__)
to_wxyz = adapt(_backend.to_wxyz, __name__)
to_xyzw = adapt(_backend.to_xyzw, __name__)
vector_part = adapt(_backend.vector_part, __name__)
