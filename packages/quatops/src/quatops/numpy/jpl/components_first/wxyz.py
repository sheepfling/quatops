"""JPL NumPy API with leading component axis ``(4, ...)``.

Each quaternion stores its scalar coefficient first, in ``wxyz`` order.
"""

from ..._component_first import adapt
from .. import wxyz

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

acos = adapt(wxyz.acos, __name__)
acosh = adapt(wxyz.acosh, __name__)
add = adapt(wxyz.add, __name__)
align_sign = adapt(wxyz.align_sign, __name__)
align_vectors = adapt(wxyz.align_vectors, __name__)
asin = adapt(wxyz.asin, __name__)
asinh = adapt(wxyz.asinh, __name__)
atan = adapt(wxyz.atan, __name__)
atanh = adapt(wxyz.atanh, __name__)
boxminus = adapt(wxyz.boxminus, __name__)
boxplus = adapt(wxyz.boxplus, __name__)
canonicalize = adapt(wxyz.canonicalize, __name__)
commutator = adapt(wxyz.commutator, __name__)
conjugate = adapt(wxyz.conjugate, __name__)
cos = adapt(wxyz.cos, __name__)
cosh = adapt(wxyz.cosh, __name__)
divide = adapt(wxyz.divide, __name__)
dot = adapt(wxyz.dot, __name__)
exp = adapt(wxyz.exp, __name__)
expm1 = adapt(wxyz.expm1, __name__)
from_axis_angle = adapt(wxyz.from_axis_angle, __name__)
from_euler = adapt(wxyz.from_euler, __name__)
from_hamilton = adapt(wxyz.from_hamilton, __name__)
from_homogeneous_matrix = adapt(wxyz.from_homogeneous_matrix, __name__)
from_mrp = adapt(wxyz.from_mrp, __name__)
from_rotation_matrix = adapt(wxyz.from_rotation_matrix, __name__)
from_rotation_vector = adapt(wxyz.from_rotation_vector, __name__)
from_rotvec = adapt(wxyz.from_rotvec, __name__)
from_two_vectors = adapt(wxyz.from_two_vectors, __name__)
from_wxyz = adapt(wxyz.from_wxyz, __name__)
from_xyzw = adapt(wxyz.from_xyzw, __name__)
integrate_angular_velocity = adapt(wxyz.integrate_angular_velocity, __name__)
integrate_angular_velocity_samples = adapt(wxyz.integrate_angular_velocity_samples, __name__)
inverse = adapt(wxyz.inverse, __name__)
left_divide = adapt(wxyz.left_divide, __name__)
log = adapt(wxyz.log, __name__)
log10 = adapt(wxyz.log10, __name__)
log1p = adapt(wxyz.log1p, __name__)
log2 = adapt(wxyz.log2, __name__)
make_sign_continuous = adapt(wxyz.make_sign_continuous, __name__)
multiply = adapt(wxyz.multiply, __name__)
negate = adapt(wxyz.negate, __name__)
nlerp = adapt(wxyz.nlerp, __name__)
norm = adapt(wxyz.norm, __name__)
norm_squared = adapt(wxyz.norm_squared, __name__)
normalize = adapt(wxyz.normalize, __name__)
pow_real = adapt(wxyz.pow_real, __name__)
power = adapt(wxyz.power, __name__)
power_quaternion = adapt(wxyz.power_quaternion, __name__)
quaternion_derivative = adapt(wxyz.quaternion_derivative, __name__)
random_quaternion = adapt(wxyz.random_quaternion, __name__)
random_rotation = adapt(wxyz.random_rotation, __name__)
right_divide = adapt(wxyz.right_divide, __name__)
rotate = adapt(wxyz.rotate, __name__)
rotation_covariance = adapt(wxyz.rotation_covariance, __name__)
rotation_distance = adapt(wxyz.rotation_distance, __name__)
rotation_mean = adapt(wxyz.rotation_mean, __name__)
rotations_equivalent = adapt(wxyz.rotations_equivalent, __name__)
scalar_part = adapt(wxyz.scalar_part, __name__)
scale = adapt(wxyz.scale, __name__)
sin = adapt(wxyz.sin, __name__)
sinh = adapt(wxyz.sinh, __name__)
skew_matrix = adapt(wxyz.skew_matrix, __name__)
slerp = adapt(wxyz.slerp, __name__)
so3_adjoint = adapt(wxyz.so3_adjoint, __name__)
so3_left_jacobian = adapt(wxyz.so3_left_jacobian, __name__)
so3_left_jacobian_inverse = adapt(wxyz.so3_left_jacobian_inverse, __name__)
so3_right_jacobian = adapt(wxyz.so3_right_jacobian, __name__)
so3_right_jacobian_inverse = adapt(wxyz.so3_right_jacobian_inverse, __name__)
sqrt = adapt(wxyz.sqrt, __name__)
squad = adapt(wxyz.squad, __name__)
subtract = adapt(wxyz.subtract, __name__)
swing_twist = adapt(wxyz.swing_twist, __name__)
tan = adapt(wxyz.tan, __name__)
tanh = adapt(wxyz.tanh, __name__)
to_axis_angle = adapt(wxyz.to_axis_angle, __name__)
to_euler = adapt(wxyz.to_euler, __name__)
to_euler_with_status = adapt(wxyz.to_euler_with_status, __name__)
to_hamilton = adapt(wxyz.to_hamilton, __name__)
to_homogeneous_matrix = adapt(wxyz.to_homogeneous_matrix, __name__)
to_left_matrix = adapt(wxyz.to_left_matrix, __name__)
to_mrp = adapt(wxyz.to_mrp, __name__)
to_right_matrix = adapt(wxyz.to_right_matrix, __name__)
to_rotation_matrix = adapt(wxyz.to_rotation_matrix, __name__)
to_rotation_vector = adapt(wxyz.to_rotation_vector, __name__)
to_rotvec = adapt(wxyz.to_rotvec, __name__)
to_wxyz = adapt(wxyz.to_wxyz, __name__)
to_xyzw = adapt(wxyz.to_xyzw, __name__)
vector_part = adapt(wxyz.vector_part, __name__)
