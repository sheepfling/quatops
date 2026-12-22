"""Deterministic conversion contracts, independent of registry selectors."""

from __future__ import annotations

from collections.abc import Iterator
from importlib import import_module
from math import cos, pi, sin, sqrt
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from tests.oracle_support import NUMPY_MODULES, SCALAR_MODULES

STORAGE = (
    "from_wxyz",
    "from_xyzw",
    "to_wxyz",
    "to_xyzw",
    "from_hamilton",
    "to_hamilton",
)
ANGLES = (
    "from_axis_angle",
    "to_axis_angle",
    "from_rotvec",
    "to_rotvec",
    "from_rotation_vector",
    "to_rotation_vector",
)
EULER = ("from_euler", "to_euler", "to_euler_with_status")
MATRICES = (
    "from_rotation_matrix",
    "to_rotation_matrix",
    "from_homogeneous_matrix",
    "to_homogeneous_matrix",
)
OTHER = ("from_mrp", "to_mrp", "swing_twist")
CONVERSIONS = STORAGE + ANGLES + EULER + MATRICES + OTHER
CANONICAL = (
    tuple(
        m for m in SCALAR_MODULES if m.startswith(("quatops.python.", "quatops.types."))
    )
    + NUMPY_MODULES
)


def variants(op: str, numpy: bool) -> Iterator[str]:
    yield from ("nonfinite", "malformed")
    if numpy:
        yield from ("batch", "empty", "invalid_batch", "invalid_dtype")
    if op in STORAGE:
        yield from ("order", "zero_coefficients")
        return
    yield "quarter_turn"
    if not op.startswith("from_"):
        yield "zero_input"
    if op in ANGLES:
        yield from ("identity", "half_turn")
    if op in ("from_axis_angle", "swing_twist"):
        yield "zero_axis"
    if op in ("from_mrp", "to_mrp"):
        yield from ("identity", "shadow")
    if op == "swing_twist":
        yield "orthogonal"
    if op in MATRICES and op.startswith("from_"):
        yield from ("reflection", "tolerance", "bad_tolerance")
    if "homogeneous" in op:
        yield "translation"
    if op == "from_homogeneous_matrix":
        yield "bottom_row"
    if op in EULER:
        yield from ("degrees", "mixed_case")
        if op.startswith("to_"):
            yield from ("gimbal", "bad_gimbal")
        if numpy:
            yield "axes"


PARAMETERS = [
    (module, f"{op}.{variant}")
    for module in CANONICAL
    for op in CONVERSIONS
    if not op.endswith("_hamilton") or "jpl" in module
    for variant in variants(op, module in NUMPY_MODULES)
]


def stored(module: str, h: tuple[float, ...]) -> tuple[float, float, float, float]:
    """Encode a Hamilton wxyz fixture without using the conversion under test."""
    w, x, y, z = h
    if "jpl" in module:
        x, y, z = -x, -y, -z
    last = module.endswith(".xyzw") or (module not in NUMPY_MODULES and "jpl" in module)
    return (x, y, z, w) if last else (w, x, y, z)


def example(module: str, op: str, variant: str) -> tuple[tuple[Any, ...], Any]:
    """Return positional inputs and expected outputs for one sample."""
    if op in STORAGE:
        h = (
            (0.0,) * 4
            if variant in ("zero_coefficients", "identity")
            else (-2.0, 3.0, -5.0, 7.0)
        )
        w, x, y, z = h
        if "jpl" in module:
            x, y, z = -x, -y, -z
        external = {"wxyz": (w, x, y, z), "xyzw": (x, y, z, w), "hamilton": h}[
            op.split("_")[1]
        ]
        native = stored(module, h)
        return (
            ((external,), native) if op.startswith("from_") else ((native,), external)
        )

    unit = stored(module, (sqrt(0.5), 0, 0, sqrt(0.5)))
    scaled = stored(module, (-2.0, 0, 0, -2.0))
    identity = stored(module, (1.0, 0, 0, 0))
    xyz = (0.0, 0.0, pi / 2)
    if variant == "identity":
        unit = scaled = identity
        xyz = (0.0, 0.0, 0.0)
    if op in ANGLES:
        aa = (0.0, 0.0, 1.0, pi / 2)
        if variant == "identity":
            aa = (1.0, 0.0, 0.0, 0.0)
        if variant == "half_turn":
            unit = stored(module, (0.0, 1.0, 0.0, 0.0))
            scaled = stored(module, (0.0, -2.0, 0.0, 0.0))
            aa, xyz = (1.0, 0.0, 0.0, pi), (pi, 0.0, 0.0)
        if op == "from_axis_angle":
            return (
                (*(3 * x for x in aa[:3]), -aa[3] if variant == "half_turn" else aa[3]),
            ), unit
        if op.startswith("from_"):
            return ((-pi, 0.0, 0.0) if variant == "half_turn" else xyz,), unit
        return (scaled,), aa if op == "to_axis_angle" else xyz
    if op in MATRICES:
        matrix = np.eye(4 if "homogeneous" in op else 3)
        if variant != "identity":
            matrix[:2, :2] = ((0, -1), (1, 0))
        if variant == "translation":
            matrix[:3, 3] = (2.0, -4.0, 5.0)
        if op.startswith("from_"):
            return (matrix,), unit
        return (
            (scaled, (2.0, -4.0, 5.0)) if variant == "translation" else (scaled,)
        ), matrix
    if op in EULER:
        angles = (90.0, 0.0, 0.0) if variant == "degrees" else xyz
        return ((angles,), unit) if op == "from_euler" else ((scaled,), angles)
    if op == "swing_twist":
        if variant == "identity":
            return (identity, (0.0, 0.0, 1.0)), (identity, identity)
        if variant == "orthogonal":
            swing = stored(module, (0, -1.0, 0, 0))
            return (swing, (0.0, 0.0, 1.0)), (swing, identity)
        return (scaled, (0.0, 0.0, 2.0)), (identity, tuple(-x for x in unit))
    sigma = (0.0, 0.0, sqrt(2) - 1)
    if variant == "identity":
        sigma = (0.0, 0.0, 0.0)
    if variant == "shadow":
        unit = scaled = stored(module, (0.6, 0.0, 0.0, -0.8))
        sigma = (0.0, 0.0, 2.0 if op == "from_mrp" else -0.5)
    return ((sigma,), unit) if op == "from_mrp" else ((scaled,), sigma)


def check_batch(
    api: ModuleType,
    op: str,
    args: tuple[Any, ...],
    expected: Any,
    empty: bool,
) -> bool | pytest.ExceptionInfo[Exception]:
    """Vary one batch dimension and broadcast the other with read-only inputs."""
    second, reference = example(api.__name__, op, "identity")
    shape = (2, 0 if empty else 5)

    def batch(left: Any, right: Any) -> np.ndarray:
        value = np.stack([left, right]).astype(float)
        expanded = np.broadcast_to(value[:, None], shape + value.shape[1:])
        if ".components_first." in api.__name__:
            return np.moveaxis(expanded, (0, 1), (-2, -1))
        return expanded

    output: tuple[np.ndarray, ...] | np.ndarray
    inputs = [batch(a, b) for a, b in zip(args, second)]
    if op == "swing_twist":
        output = tuple(batch(a, b) for a, b in zip(expected, reference))
    else:
        output = batch(expected, reference)
    return assert_result(api, op, getattr(api, op)(*inputs), output, shape)


def assert_result(
    api: ModuleType,
    op: str,
    result: Any,
    expected: Any,
    shape: tuple[int, ...] = (),
    lock: bool = False,
    atol: float = 2e-13,
) -> bool:
    numpy = api.__name__ in NUMPY_MODULES
    if op == "to_euler_with_status":
        mask = np.asarray(result.gimbal_lock)
        assert mask.shape == shape and mask.dtype == np.bool_
        np.testing.assert_array_equal(mask, np.full(shape, lock))
        result = result.angles
    if op == "swing_twist":
        swing, twist = result
        for factor, reference in zip((swing, twist), expected):
            if numpy:
                assert factor.dtype == np.float64
            else:
                if api.__name__.startswith("quatops.types."):
                    assert type(factor) is api.Quaternion
                else:
                    assert type(factor) is tuple
                factor = tuple(factor)
            assert np.shape(factor) == np.shape(reference)
            np.testing.assert_allclose(factor, reference, atol=atol, rtol=2e-13)
        return True
    if numpy:
        assert result.dtype == np.float64
    elif op in ("to_rotation_matrix", "to_homogeneous_matrix"):
        assert type(result) is tuple and all(type(row) is tuple for row in result)
    else:
        if api.__name__.startswith("quatops.types.") and op not in (
            "to_wxyz",
            "to_xyzw",
            "to_hamilton",
        ):
            cls = (
                api.Quaternion
                if op.startswith("from_")
                else api.AxisAngle
                if op == "to_axis_angle"
                else api.RotVec
            )
            assert type(result) is cls
        else:
            assert type(result) is tuple
        result = tuple(result)
    assert np.shape(result) == np.shape(expected)
    np.testing.assert_allclose(result, expected, atol=atol, rtol=2e-13)
    return True


def check(
    api: ModuleType,
    op: str,
    variant: str,
) -> bool | pytest.ExceptionInfo[Exception] | list[Any]:
    fn = getattr(api, op)
    args, expected = example(api.__name__, op, variant)
    x = np.array(args[0], dtype=float)
    if variant == "invalid_batch":
        invalid = np.stack([x, x])
        invalid[1].flat[0] = np.nan
        if ".components_first." in api.__name__:
            invalid = np.moveaxis(invalid, 0, -1)
        return pytest.raises(ValueError, fn, invalid, *args[1:])
    if variant == "invalid_dtype":
        return pytest.raises(ValueError, fn, x.astype(complex), *args[1:])
    if variant in (
        "malformed",
        "nonfinite",
        "zero_input",
        "zero_axis",
        "reflection",
        "bottom_row",
    ):
        if variant == "malformed":
            x = x[:-1]
        elif variant == "nonfinite":
            x.flat[0] = np.nan
        elif variant == "reflection":
            x[0] *= -1
        elif variant == "bottom_row":
            x[3, 0] = 0.25
        elif variant == "zero_axis" and op == "swing_twist":
            args = (x, (0.0, 0.0, 0.0))
        else:
            x.fill(0)
        return pytest.raises(ValueError, fn, x, *args[1:])
    if variant in ("bad_tolerance", "bad_gimbal", "mixed_case"):
        invalid_options: dict[str, list[dict[str, Any]]] = {
            "bad_tolerance": [{"atol": t} for t in (-1.0, 1.0)],
            "bad_gimbal": [{"gimbal_tolerance": t} for t in (-1.0, pi / 2)],
            "mixed_case": [{"sequence": "xYz"}],
        }
        return [
            pytest.raises(ValueError, fn, *args, **kwargs)
            for kwargs in invalid_options[variant]
        ]
    if variant == "tolerance":
        x[2, 2] += 2e-5
        with pytest.raises(ValueError):
            fn(x, atol=1e-6)
        result = fn(x, atol=1e-4)
        np.testing.assert_allclose(np.linalg.norm(tuple(result)), 1.0, rtol=1e-14)
        # A noisy matrix need not recover the exact noiseless rotation.
        return assert_result(api, op, result, expected, atol=2e-5)
    if variant == "gimbal":
        pitch = pi / 2 - 1e-5
        q = stored(api.__name__, (cos(pitch / 2), 0, sin(pitch / 2), 0))
        result = fn(q, degrees=True, gimbal_tolerance=2e-5)
        return assert_result(api, op, result, (0.0, 90.0, 0.0), lock=True)
    if variant == "axes":
        source = np.broadcast_to(x[:, None], (2, len(x), 5))
        output = np.broadcast_to(expected, (2, 5, len(expected)))
        axes = (
            {"angle_axis": 1, "component_axis": 2}
            if op == "from_euler"
            else {"angle_axis": 2, "component_axis": 1}
        )
        return assert_result(api, op, fn(source, **axes), output, (2, 5))
    if variant in ("batch", "empty"):
        return check_batch(api, op, args, expected, variant == "empty")
    options = {"sequence": "ZYX", "degrees": True} if variant == "degrees" else {}
    return assert_result(api, op, fn(*args, **options), expected)


@pytest.mark.parametrize("module,requirement", PARAMETERS)
def test_conversion(
    request: pytest.FixtureRequest, module: str, requirement: str
) -> None:
    api = import_module(module)
    op, variant = requirement.split(".")
    verified = check(api, op, variant)
    assert verified
    request.node.user_properties.append(
        ("verified_contract", (requirement, api.__name__))
    )
