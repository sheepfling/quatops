"""Algebra contracts in native storage, checked without calling other kernels."""

from __future__ import annotations

from collections.abc import Iterator
from importlib import import_module
from math import hypot
from types import ModuleType
from typing import Any

import numpy as np
import pytest

from tests.oracle_support import NUMPY_MODULES, SCALAR_MODULES

QUOTIENTS = ("divide", "right_divide", "left_divide")
BINARY = ("multiply", "commutator", "dot", "add", "subtract", *QUOTIENTS)
REDUCTIONS = ("scalar_part", "norm", "norm_squared", "dot")
MATRICES = ("to_left_matrix", "to_right_matrix")
ALGEBRA = (
    *BINARY,
    *MATRICES,
    "scalar_part",
    "vector_part",
    "norm",
    "norm_squared",
    "inverse",
    "normalize",
    "scale",
    "negate",
    "conjugate",
)
UNDEFINED_ZERO = ("normalize", "inverse", *QUOTIENTS)
OVERFLOW = (
    "add",
    "subtract",
    "multiply",
    "dot",
    "norm",
    "norm_squared",
    "scale",
    "inverse",
)
CANONICAL = (
    tuple(
        m for m in SCALAR_MODULES if m.startswith(("quatops.python.", "quatops.types."))
    )
    + NUMPY_MODULES
)


def variants(op: str, numpy: bool) -> Iterator[str]:
    yield from ("coefficients", "zero", "malformed", "nonfinite")
    if op in BINARY:
        yield "invalid_rhs"
    if op in ("multiply", "commutator", *QUOTIENTS):
        yield "basis_order"
    if op in QUOTIENTS:
        yield "zero_numerator"
    if op == "scale":
        yield from ("invalid_factor", "zero_factor")
    if op in ("norm", "normalize"):
        yield "subnormal"
    if op == "inverse":
        yield "two_sided"
    if op in ("norm", "normalize", "inverse"):
        yield from ("large", "tiny")
    if op in OVERFLOW:
        yield "overflow"
    if numpy:
        yield from ("batch", "empty", "invalid_batch", "invalid_dtype")
        if op in BINARY:
            yield "incompatible_shapes"
        if op in UNDEFINED_ZERO:
            yield "mixed_zero"


PARAMETERS = [
    (m, f"{op}.{v}")
    for m in CANONICAL
    for op in ALGEBRA
    for v in variants(op, m in NUMPY_MODULES)
]


def scalar_last(module: str) -> bool:
    return module.endswith(".xyzw") or ("jpl" in module and module not in NUMPY_MODULES)


def pack(module: str, values: np.ndarray) -> np.ndarray:
    """Permute wxyz coefficients without changing their convention."""
    return np.roll(values, -1, axis=-1) if scalar_last(module) else values


def reference(
    module: str,
    op: str,
    a: np.ndarray,
    b: np.ndarray | float,
) -> float | np.ndarray:
    """Evaluate one wxyz sample using the product's real and vector blocks."""
    w, x, y, z = a
    sign = -1 if "jpl" in module else 1
    conjugate = np.array([1, -1, -1, -1])
    if op in REDUCTIONS:
        if op == "scalar_part":
            return w
        if op == "norm":
            return hypot(*a)
        return a @ (b if op == "dot" else a)
    if op == "vector_part":
        return a[1:]
    if op in MATRICES:
        s = sign if op == "to_left_matrix" else -sign
        matrix = np.array(
            [
                [w, -x, -y, -z],
                [x, w, -s * z, s * y],
                [y, s * z, w, -s * x],
                [z, -s * y, s * x, w],
            ]
        )
        return np.roll(matrix, (-1, -1), axis=(0, 1)) if scalar_last(module) else matrix

    def product(lhs: np.ndarray, rhs: np.ndarray) -> np.ndarray:
        vector = lhs[0] * rhs[1:] + rhs[0] * lhs[1:] + sign * np.cross(lhs[1:], rhs[1:])
        return np.r_[lhs[0] * rhs[0] - lhs[1:] @ rhs[1:], vector]

    # Batch cases supply a scalar for scale and as a placeholder for unary operations.
    b = np.asarray(b)
    formulas = {
        "add": lambda: a + b,
        "subtract": lambda: a - b,
        "scale": lambda: a * b,
        "negate": lambda: -a,
        "conjugate": lambda: a * conjugate,
        "normalize": lambda: a / hypot(*a),
        "inverse": lambda: a * conjugate / (a @ a),
        "multiply": lambda: product(a, b),
        "commutator": lambda: np.r_[0.0, 2 * sign * np.cross(a[1:], b[1:])],
        "left_divide": lambda: product(a * conjugate, b) / (a @ a),
        "right_divide": lambda: product(a, b * conjugate) / (b @ b),
    }
    return pack(module, formulas["right_divide" if op == "divide" else op]())


def arguments(op: str, a: object, b: object) -> tuple[object] | tuple[object, object]:
    if op in BINARY or op == "scale":
        return a, b
    return (a,)


def assert_result(api: ModuleType, op: str, actual: Any, expected: Any) -> bool:
    if api.__name__ in NUMPY_MODULES:
        assert actual.dtype == np.float64
    elif op in REDUCTIONS:
        assert type(actual) is float
    elif op in MATRICES:
        assert type(actual) is tuple and all(type(row) is tuple for row in actual)
    else:
        if api.__name__.startswith("quatops.types."):
            assert type(actual) is (
                api.RotVec if op == "vector_part" else api.Quaternion
            )
        else:
            assert type(actual) is tuple
        actual = tuple(actual)
    assert np.shape(actual) == np.shape(expected)
    np.testing.assert_allclose(actual, expected, rtol=3e-14, atol=0)
    return True


def check_batch(
    api: ModuleType,
    op: str,
    variant: str,
    a: np.ndarray,
    b: np.ndarray,
) -> bool | pytest.ExceptionInfo[Exception]:
    module = api.__name__
    first = ".components_first." in module
    fn = getattr(api, op)

    def orient(values: np.ndarray) -> np.ndarray:
        data = pack(module, values)
        if first:
            data = np.moveaxis(data, -1, 0)
        data.flags.writeable = False
        return data

    left = np.stack((a, -2 * a))[:, None, :]
    right = np.stack((b, -b, 2 * b))[None, :, :]
    if variant == "incompatible_shapes":
        return pytest.raises(ValueError, fn, orient(left[:, 0]), orient(right[0]))
    if variant == "mixed_zero":
        if op in ("divide", "right_divide"):
            right[0, 1] = 0
        else:
            left[1, 0] = 0
    if variant == "invalid_batch":
        left[1, 0, 1] = np.nan
    if variant == "invalid_dtype":
        left = left.astype(complex)
    if variant == "empty":
        left = left[:0]
    if op not in BINARY:
        left = np.broadcast_to(left, (len(left), 3, 4))
    factor = -2.5
    args = arguments(op, orient(left), orient(right) if op in BINARY else factor)
    if variant in ("invalid_batch", "invalid_dtype", "mixed_zero"):
        return pytest.raises(ValueError, fn, *args)
    shape = (len(left), 3)
    sample = reference(module, op, a, b if op in BINARY else factor)
    expected = np.empty(shape + np.shape(sample))
    for i, j in np.ndindex(shape):
        expected[i, j] = reference(
            module, op, left[i, 0], right[0, j] if op in BINARY else factor
        )
    if first:
        expected = np.moveaxis(expected, (0, 1), (-2, -1))
    with np.errstate(all="raise"):
        return assert_result(api, op, fn(*args), expected)


def check(
    api: ModuleType,
    op: str,
    variant: str,
) -> bool | pytest.ExceptionInfo[Exception] | list[Any]:
    module = api.__name__
    fn = getattr(api, op)
    a = np.array([-2.0, 1.0, 2.0, -1.0])
    operand = np.array([3.0, 2.0, -1.0, 1.0])
    if variant in (
        "batch",
        "empty",
        "invalid_batch",
        "invalid_dtype",
        "mixed_zero",
        "incompatible_shapes",
    ):
        return check_batch(api, op, variant, a, operand)
    b: np.ndarray | float = operand
    if op == "scale":
        b = 0.0 if variant == "zero_factor" else -2.5
    if variant == "subnormal":
        tiny = float.fromhex("0x1p-1074")
        expected = 2 * tiny if op == "norm" else np.full(4, 0.5)
        return assert_result(api, op, fn((tiny,) * 4), expected)
    if variant == "two_sided":
        # This non-unit sample has an exactly representable inverse.
        value = np.array([1.0, 1.0, -1.0, 1.0])
        native = tuple(pack(module, value))
        inverse = np.asarray(tuple(fn(native)))
        if scalar_last(module):
            inverse = np.roll(inverse, 1)
        identity = pack(module, np.array([1.0, 0.0, 0.0, 0.0]))
        for first, second in ((value, inverse), (inverse, value)):
            np.testing.assert_array_equal(
                reference(module, "multiply", first, second), identity
            )
        return True
    if variant == "invalid_factor":
        return [
            pytest.raises(ValueError, fn, tuple(a), bad)
            for bad in (float("inf"), (1.0, 2.0))
        ]
    if variant == "invalid_rhs":
        return [
            pytest.raises(ValueError, fn, tuple(a), bad)
            for bad in ((1.0,) * 3, (float("nan"),) * 4)
        ]
    if variant in ("malformed", "nonfinite"):
        bad = (1.0,) * 3 if variant == "malformed" else (float("inf"),) * 4
        return pytest.raises(
            ValueError, fn, *arguments(op, bad, tuple(b) if op in BINARY and isinstance(b, np.ndarray) else b)
        )
    if variant == "overflow":
        huge = (1e308,) * 4
        lhs = (5e-324,) * 4 if op == "inverse" else huge
        rhs = 2.0 if op == "scale" else (-1e308,) * 4 if op == "subtract" else huge
        return pytest.raises(OverflowError, fn, *arguments(op, lhs, rhs))
    if variant in ("large", "tiny"):
        magnitude = 1e300 if variant == "large" else 1e-300
        q = tuple(pack(module, np.full(4, magnitude)))
        expected_parts = {
            "norm": 2 * magnitude,
            "normalize": np.full(4, 0.5),
            "inverse": pack(module, np.array([0.25, -0.25, -0.25, -0.25]) / magnitude),
        }
        return assert_result(api, op, fn(q), expected_parts[op])
    if variant in ("zero", "zero_numerator"):
        # Only the left quotient uses the first operand as divisor.
        zero_rhs = op in ("divide", "right_divide")
        if variant == "zero_numerator":
            zero_rhs = op == "left_divide"
        if zero_rhs:
            b = np.zeros(4)
        else:
            a = np.zeros(4)
    pairs = [(a, b)]
    if variant == "basis_order":
        i, j = np.eye(4)[1:3]
        pairs = [(2 * i, 3 * j), (3 * j, 2 * i)]
    for left, right in pairs:
        args = arguments(
            op,
            tuple(pack(module, left)),
            tuple(pack(module, right)) if op in BINARY and isinstance(right, np.ndarray) else right,
        )
        if variant == "zero" and op in UNDEFINED_ZERO:
            return pytest.raises(ValueError, fn, *args)
        assert_result(api, op, fn(*args), reference(module, op, left, right))
    return True


@pytest.mark.parametrize("module,requirement", PARAMETERS)
def test_algebra(request: pytest.FixtureRequest, module: str, requirement: str) -> None:
    api = import_module(module)
    op, variant = requirement.split(".")
    verified = check(api, op, variant)
    assert verified
    request.node.user_properties.append(
        ("verified_contract", (requirement, api.__name__))
    )
