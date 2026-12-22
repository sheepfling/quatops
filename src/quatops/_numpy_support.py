"""Shared validation and result helpers for NumPy quaternion operations."""

from __future__ import annotations as _annotations

import logging as _logging
from typing import Any as _Any
from typing import NamedTuple as _NamedTuple

import numpy as _np

_LOGGER = _logging.getLogger("quatops._numpy")


def _warn_numba_failure(operation: str, error: Exception) -> None:
    """Report a broken optional accelerator without affecting the result."""
    if isinstance(error, ModuleNotFoundError) and error.name == "numba":
        return
    _LOGGER.warning(
        "Numba %s acceleration failed; using the NumPy fallback (%s: %s)",
        operation,
        type(error).__name__,
        error,
    )


class _Scaled(_NamedTuple):
    scale: _np.ndarray
    unit_scale: _np.ndarray
    sum_squares: _np.ndarray


def _components(
    value: _Any, width: int, name: str, *, validate_finite: bool = True
) -> _np.ndarray:
    """Validate a trailing component axis and convert it to float64."""
    try:
        original = _np.asarray(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a real numeric array") from exc
    if original.dtype.kind not in "biuf":
        raise ValueError(f"{name} must be a real numeric array")
    if original.ndim == 0 or original.shape[-1] != width:
        raise ValueError(f"{name} must have shape (..., {width})")
    with _np.errstate(all="ignore"):
        array = original.astype(_np.float64, copy=False)
    if validate_finite and not _np.all(_np.isfinite(array)):
        raise ValueError(f"{name} must contain finite float64 values")
    return array


def _result(value: _Any) -> _Any:
    if not _np.all(_np.isfinite(value)):
        raise OverflowError("quaternion arithmetic produced a non-finite result")
    return value


def _scaled(q: _np.ndarray) -> _Scaled:
    scale = _np.max(_np.abs(q), axis=-1, keepdims=True)
    if _np.any(scale == 0):
        raise ValueError("zero quaternion has no normalization or inverse")
    with _np.errstate(all="ignore"):
        unit_scale = q / scale
        sum_squares = _np.sum(unit_scale * unit_scale, axis=-1, keepdims=True)
    return _Scaled(scale, unit_scale, sum_squares)
