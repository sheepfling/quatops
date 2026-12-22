"""Tested Hamilton and JPL quaternion operations for Python and NumPy.

Prefer Hamilton for new code. Use quatops.python.hamilton for tuples and
quatops.numpy.hamilton.wxyz for NumPy batches. Both store (w, x, y, z).
Use quatops.python.jpl (x, y, z, w) for a JPL tuple interface. Both NumPy
families support wxyz and xyzw. Add components_first before the order for
arrays shaped (4, ...). Importing quatops alone does not load NumPy.

Use help on the selected module to find functions such as multiply, rotate,
from_rotvec and slerp. Both families use active right-handed rotations.
multiply(a, b) applies b first. To convert a Hamilton wxyz rotation to JPL,
call the chosen JPL module's from_hamilton.

Source and usage guide: https://github.com/sheepfling/quatops
Machine-readable catalog: https://raw.githubusercontent.com/sheepfling/quatops/main/docs/operations.json
"""

from importlib.metadata import PackageNotFoundError as _PackageNotFoundError
from importlib.metadata import version as _distribution_version

# setuptools-scm supplies the installed distribution version at build time.
try:
    __version__ = _distribution_version("quatops")
except _PackageNotFoundError:
    # A source checkout may not have installed distribution metadata yet.
    __version__ = "0+unknown"


__all__ = ["__version__"]
