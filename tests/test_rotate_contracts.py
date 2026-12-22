"""Independently enumerated rotate cases with assertion-level receipts."""

from __future__ import annotations

import sys
from importlib import import_module
from importlib.util import find_spec
from types import ModuleType
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

from quatops import _numpy
from tests.oracle_support import NUMPY_MODULES

SCALARS = tuple(
    f"quatops.{suffix}"
    for convention in ("hamilton", "jpl")
    for suffix in (
        f"python.{convention}",
        f"types.{convention}_namedtuple",
        f"types.{convention}_dataclass",
    )
)
ALL = SCALARS + NUMPY_MODULES
ACTION = ("action", "negated", "scaled", "large_scale", "tiny_scale")
INVALID = (
    "zero_quaternion",
    "nonfinite_quaternion",
    "nonfinite_vector",
    "short_vector",
    "short_quaternion",
)
ARRAY_INVALID = ("complex_dtype", "invalid_batch", "incompatible_shapes")
BATCH = ("broadcast", "empty")
DISPATCH = ("below_threshold", "compiled", "absent", "failure")


def quarter_turn(module: str) -> tuple[float, float, float, float]:
    # Store the same physical +Z rotation independently in each layout.
    z = -1.0 if "jpl" in module else 1.0
    last = module.endswith(".xyzw") or ("jpl" in module and module in SCALARS)
    return (0.0, 0.0, z, 1.0) if last else (1.0, 0.0, 0.0, z)


def orient(module: str, array: np.ndarray) -> np.ndarray:
    return np.moveaxis(array, -1, 0) if ".components_first." in module else array


def check_rotation(
    request: pytest.FixtureRequest,
    api: ModuleType,
    q: Any,
    v: Any,
    expected: Any,
) -> None:
    if expected is ValueError:
        with pytest.raises(ValueError):
            api.rotate(q, v)
    else:
        actual = api.rotate(q, v)
        if api.__name__ in NUMPY_MODULES:
            assert actual.dtype == np.float64
        assert np.shape(actual) == np.shape(expected)
        np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=1e-14)
    variant = request.node.callspec.params["variant"]
    request.node.user_properties.append(
        ("verified_contract", ("rotate." + variant, api.__name__))
    )


@pytest.mark.parametrize("variant", ACTION)
@pytest.mark.parametrize("module", ALL)
def test_action(request: pytest.FixtureRequest, module: str, variant: str) -> None:
    scale = {
        "action": 2**-0.5,
        "negated": -1.0,
        "scaled": 3.0,
        "large_scale": 1e300,
        "tiny_scale": 1e-300,
    }[variant]
    q = tuple(scale * x for x in quarter_turn(module))
    check_rotation(request, import_module(module), q, (1.0, 0.0, 0.0), (0.0, 1.0, 0.0))


def rejection_inputs(module: str, variant: str) -> tuple[Any, Any]:
    q = quarter_turn(module)
    v = (1.0, 2.0, 3.0)
    if variant == "zero_quaternion":
        return (0.0,) * 4, v
    if variant == "nonfinite_quaternion":
        return (float("nan"), *q[1:]), v
    if variant == "nonfinite_vector":
        return q, (1.0, float("inf"), 3.0)
    if variant == "short_vector":
        return q, v[:2]
    if variant == "short_quaternion":
        return q[:3], v
    if variant == "complex_dtype":
        return np.array(q, dtype=complex), v
    if variant == "invalid_batch":
        return orient(module, np.array([q, (0.0,) * 4])), v
    assert variant == "incompatible_shapes"
    return orient(module, np.tile(q, (2, 1))), orient(module, np.tile(v, (3, 1)))


@pytest.mark.parametrize(
    "module,variant",
    [(m, v) for m in ALL for v in INVALID]
    + [(m, v) for m in NUMPY_MODULES for v in ARRAY_INVALID],
)
def test_rejection(request: pytest.FixtureRequest, module: str, variant: str) -> None:
    q, v = rejection_inputs(module, variant)
    check_rotation(request, import_module(module), q, v, ValueError)


@pytest.mark.parametrize("variant", BATCH)
@pytest.mark.parametrize("module", NUMPY_MODULES)
def test_batch(request: pytest.FixtureRequest, module: str, variant: str) -> None:
    q = np.array(quarter_turn(module), dtype=np.float32)
    quaternions = np.stack([q, -q])[:, None, :]
    width = 0 if variant == "empty" else 5
    vectors = np.arange(3 * width).reshape(1, width, 3)
    quaternions.flags.writeable = vectors.flags.writeable = False
    scalar = import_module("quatops.python." + module.split(".")[2])
    expected = np.empty((2, width, 3))
    for i in range(2):
        for j in range(width):
            expected[i, j] = scalar.rotate(quarter_turn(scalar.__name__), vectors[0, j])
    check_rotation(
        request,
        import_module(module),
        orient(module, quaternions),
        orient(module, vectors),
        orient(module, expected),
    )


@pytest.mark.parametrize("variant", DISPATCH)
@pytest.mark.parametrize("module", NUMPY_MODULES)
def test_dispatch(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    module: str,
    variant: str,
) -> None:
    count = 127 if variant == "below_threshold" else 128
    if variant == "absent":
        monkeypatch.setitem(sys.modules, "numba", None)
        monkeypatch.setattr(_numpy, "_NUMBA_ROTATE", None)
        monkeypatch.setattr(_numpy, "_NUMBA_CHECKED", False)
    elif variant == "failure":
        broken = Mock(side_effect=RuntimeError("test dispatch failure"))
        monkeypatch.setattr(_numpy, "_NUMBA_CHECKED", True)
        monkeypatch.setattr(_numpy, "_NUMBA_ROTATE", broken)
    elif variant == "compiled":
        if find_spec("numba") is None:
            pytest.skip("Numba unavailable")
        kernel = _numpy._numba_rotate_kernel()
        assert kernel is not None
        called = Mock(wraps=kernel)
        monkeypatch.setattr(_numpy, "_NUMBA_ROTATE", called)
    dispatch = Mock(wraps=_numpy._numba_rotate_kernel)
    monkeypatch.setattr(_numpy, "_numba_rotate_kernel", dispatch)
    vectors = orient(module, np.tile((1.0, 2.0, 3.0), (count, 1)))
    expected = orient(module, np.tile((-2.0, 1.0, 3.0), (count, 1)))
    check_rotation(
        request, import_module(module), quarter_turn(module), vectors, expected
    )
    if variant == "below_threshold":
        dispatch.assert_not_called()
        return
    dispatch.assert_called_once()
    if variant == "compiled":
        called.assert_called_once()
        assert kernel.signatures
        assert _numpy._NUMBA_ROTATE is called
    else:
        if variant == "failure":
            broken.assert_called_once()
        assert _numpy._NUMBA_ROTATE is None
