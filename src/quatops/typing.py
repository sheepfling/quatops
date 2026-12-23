"""Shared public annotation types for scalar and array operations."""

from typing import SupportsFloat, TypeVar

from ._euler_types import EulerResult

__all__ = ["EulerResult", "FloatT"]

FloatT = TypeVar("FloatT", bound=SupportsFloat)
