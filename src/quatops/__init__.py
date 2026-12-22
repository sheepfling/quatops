"""Tested Hamilton and JPL quaternion operations for Python and NumPy.

For tuples, import quatops.python.hamilton (wxyz) or quatops.python.jpl
(xyzw). For NumPy batches, select both algebra and order, for example
quatops.numpy.hamilton.xyzw or quatops.numpy.jpl.xyzw. Add components_first
before the order for arrays shaped (4, ...). Importing quatops alone does
not load NumPy.

Use help on the selected module to find functions such as multiply, rotate,
from_rotvec and slerp. Both families use active right-handed rotations.
multiply(a, b) applies b first. To convert a Hamilton wxyz rotation to JPL,
call the chosen JPL module's from_hamilton.

Source and usage guide: https://github.com/sheepfling/quatops
Machine-readable catalog: https://raw.githubusercontent.com/sheepfling/quatops/main/docs/operations.json
"""

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _distribution_version

# setuptools-scm supplies the installed distribution version at build time.
try:
    __version__ = _distribution_version("quatops")
except PackageNotFoundError:
    # A source checkout may not have installed distribution metadata yet.
    __version__ = "0+unknown"
