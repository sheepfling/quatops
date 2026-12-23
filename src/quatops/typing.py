"""Shared public annotation types for scalar and array operations."""

from typing import SupportsFloat, TypeVar

from ._euler_types import EulerResult

FloatT = TypeVar("FloatT", bound=SupportsFloat)

__all__ = ["EulerResult", "FloatT"]
