"""Hamilton NumPy modules with the quaternion component axis at axis zero.

The leading axis has length four; ``wxyz`` or ``xyzw`` separately specifies
the coefficient order within each quaternion.
"""

from typing import TYPE_CHECKING

# Python loads these children on demand. Eager imports would load NumPy.
if TYPE_CHECKING:
    from . import wxyz, xyzw  # noqa: TC004

__all__ = ["wxyz", "xyzw"]
