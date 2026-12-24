"""Check public array annotations across NumPy versions.

NumPy 1.x leaves both parameters of bare ndarray unknown. The public
contract supports NumPy 1.20, before NDArray, and tests exactly that bare
return type. Keep assert_type checks active for every operation below.
"""

# pyright: reportMissingTypeArgument=false, reportUnknownMemberType=false

from typing import Union

from numpy import bool_, float64, ndarray
from typing_extensions import assert_type

from quatops.hamilton import numpy_wxyz as hw
from quatops.hamilton import numpy_xyzw as hx
from quatops.jpl import numpy_wxyz as jw
from quatops.jpl import numpy_xyzw as jx
from quatops.typing import EulerResult

q = (1.0, 0.0, 0.0, 0.0)
assert_type(hw.rotate(q, (1.0, 0.0, 0.0)), ndarray)
assert_type(hw.add(q, q), ndarray)
assert_type(hw.subtract(q, q), ndarray)
assert_type(hw.negate(q), ndarray)
assert_type(hw.scale(q, 2), ndarray)
assert_type(hw.divide(lhs=q, rhs=q), ndarray)
assert_type(hx.to_axis_angle((0.0, 0.0, 0.0, 1.0)), ndarray)
assert_type(jw.from_hamilton(q), ndarray)
assert_type(jx.to_hamilton((0.0, 0.0, 0.0, 1.0)), ndarray)

from quatops.hamilton import numpy_wxyz_components_first as hw_first
from quatops.hamilton import numpy_xyzw_components_first as hx_first
from quatops.jpl import numpy_wxyz_components_first as jw_first
from quatops.jpl import numpy_xyzw_components_first as jx_first
from quatops.numpy.hamilton import wxyz as backend_hw
from quatops.numpy.hamilton import xyzw as backend_hx
from quatops.numpy.hamilton.components_first import wxyz as backend_hw_first
from quatops.numpy.hamilton.components_first import xyzw as backend_hx_first
from quatops.numpy.jpl import wxyz as backend_jw
from quatops.numpy.jpl import xyzw as backend_jx
from quatops.numpy.jpl.components_first import wxyz as backend_jw_first
from quatops.numpy.jpl.components_first import xyzw as backend_jx_first

assert_type(backend_hw.rotate(q, (1.0, 0.0, 0.0)), ndarray)
assert_type(backend_hx.to_axis_angle((0.0, 0.0, 0.0, 1.0)), ndarray)
assert_type(backend_jw.from_hamilton(q), ndarray)
assert_type(backend_jx.to_hamilton((0.0, 0.0, 0.0, 1.0)), ndarray)
assert_type(backend_hw_first.rotate(q, (1.0, 0.0, 0.0)), ndarray)
assert_type(backend_hx_first.to_axis_angle((0.0, 0.0, 0.0, 1.0)), ndarray)
assert_type(backend_jw_first.from_hamilton(q), ndarray)
assert_type(backend_jx_first.to_hamilton((0.0, 0.0, 0.0, 1.0)), ndarray)
assert_type(backend_hw.dot(q, q), ndarray)
assert_type(backend_hw.norm_squared(q), ndarray)
assert_type(backend_hw.left_divide(q, q), ndarray)
assert_type(backend_hw.right_divide(q, q), ndarray)
assert_type(backend_hw.norm(q), Union[ndarray, float64])
assert_type(backend_hw.rotation_distance(q, q), Union[ndarray, float64])
assert_type(backend_hw.to_euler_with_status(q), EulerResult)
assert_type(backend_jx_first.to_euler_with_status((0.0, 0.0, 0.0, 1.0)), EulerResult)
assert_type(backend_hw.rotations_equivalent(q, q), Union[ndarray, bool_])
assert_type(backend_hw.canonicalize(q), ndarray)
assert_type(backend_hw.from_rotation_matrix(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))), ndarray)
assert_type(backend_hw.from_two_vectors((1.0, 0.0, 0.0), (0.0, 1.0, 0.0)), ndarray)
assert_type(backend_hw.tan(q), ndarray)
assert_type(backend_hw_first.from_rotation_matrix(((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))), ndarray)
assert_type(hw_first.rotate(q, (1.0, 0.0, 0.0)), ndarray)
assert_type(hx_first.to_axis_angle((0.0, 0.0, 0.0, 1.0)), ndarray)
assert_type(jw_first.from_hamilton(q), ndarray)
assert_type(jx_first.to_hamilton((0.0, 0.0, 0.0, 1.0)), ndarray)
