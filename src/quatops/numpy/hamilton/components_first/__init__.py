"""Hamilton NumPy modules with the quaternion component axis at axis zero.

The leading axis has length four; ``wxyz`` or ``xyzw`` separately specifies
the coefficient order within each quaternion.
"""

# Python loads these submodules on an explicit or wildcard import.
__all__ = ["wxyz", "xyzw"]
