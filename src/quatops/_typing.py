"""Shared scalar input types for the dependency-free Python APIs."""

from typing import SupportsFloat as _SupportsFloat
from typing import TypeVar as _TypeVar

FloatLike = _SupportsFloat
FloatT = _TypeVar("FloatT", bound=_SupportsFloat)

__all__ = ["FloatLike", "FloatT"]
