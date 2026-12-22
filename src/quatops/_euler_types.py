"""Shared result record for Euler extraction APIs."""

from typing import Any as _Any
from typing import NamedTuple as _NamedTuple


class EulerResult(_NamedTuple):
    """Euler angles and a flag identifying singular or tolerance-snapped input."""

    angles: _Any
    gimbal_lock: _Any


__all__ = ["EulerResult"]
