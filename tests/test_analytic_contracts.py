"""Principal branches, exceptional inputs and independent slice references."""

from __future__ import annotations

import cmath
import math
from collections.abc import Callable, Iterator
from importlib import import_module
from importlib.util import find_spec
from types import ModuleType
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest

from quatops import _numpy
from tests.oracle_support import NUMPY_MODULES, SCALAR_MODULES

INVERSE = ("asin", "acos", "atan", "asinh", "acosh", "atanh")
LOGS = ("log", "log2", "log10")
POWERS = ("power", "pow_real", "power_quaternion")
ANALYTIC = (
    *INVERSE,
    *LOGS,
    *POWERS,
    "sin",
    "cos",
    "tan",
    "sinh",
    "cosh",
    "tanh",
    "exp",
    "expm1",
    "log1p",
    "sqrt",
)
CANONICAL = (
    tuple(
        m for m in SCALAR_MODULES if m.startswith(("quatops.python.", "quatops.types."))
    )
    + NUMPY_MODULES
)
ZERO = (0.0, 0.0, 0.0, 0.0)
ONE = (1.0, 0.0, 0.0, 0.0)
SAMPLE = (0.375, 0.25, -0.5, 0.125)


def variants(op: str, numpy: bool) -> Iterator[str]:
    yield from ("slice", "zero", "negative_real", "malformed", "nonfinite")
    if op in (*INVERSE, *POWERS, *LOGS, "log1p", "sqrt"):
        yield "near_cut"
    if op in POWERS:
        yield from ("zero_exponent", "invalid_exponent")
        if op == "power_quaternion":
            yield "left_product"
        else:
            yield from ("integer", "zero_negative")
    if op in ("log1p", "expm1"):
        yield "tiny_increment"
    if op == "log1p":
        yield "singularity"
    if op in ("atan", "atanh"):
        yield "pole"
    if op in ("exp", "expm1", "sin", "cos", "sinh", "cosh"):
        yield "overflow"
    if numpy:
        yield from ("batch", "empty", "invalid_batch", "invalid_dtype")
        if op in (*INVERSE, "log1p", "log2", "log10"):
            yield "compiled_branch"
        if op in ("atan", "atanh"):
            yield "compiled_pole"
        if op == "power_quaternion":
            yield from ("broadcast", "incompatible_shapes")


PARAMETERS = [
    (m, f"{op}.{v}")
    for m in CANONICAL
    for op in ANALYTIC
    for v in variants(op, m in NUMPY_MODULES)
]


def reference(op: str, q: tuple[float, ...], jpl: bool) -> tuple[float, ...]:
    """Lift the complex principal value into the input's coefficient slice."""
    w, *vector = q
    radius = math.hypot(*vector)
    z = complex(w, radius)
    if op in POWERS or op == "sqrt":
        value = cmath.sqrt(z)
    elif op == "log2":
        value = cmath.log(z) / math.log(2)
    elif op == "log1p":
        value = cmath.log(1 + z)
    elif op == "expm1":
        value = cmath.exp(z) - 1
    else:
        value = getattr(cmath, op)(z)
    if radius:
        return (value.real, *(value.imag * x / radius for x in vector))
    sign = -1 if jpl and op in INVERSE else 1
    return (value.real, sign * value.imag, 0.0, 0.0)


def native(module: str, values: Any) -> tuple[float, ...] | np.ndarray:
    """Permute wxyz data and place the component axis without changing signs."""
    scalar = module not in NUMPY_MODULES
    last = module.endswith(".xyzw") or (scalar and "jpl" in module)
    if scalar:
        w, x, y, z = values
        return (x, y, z, w) if last else tuple(values)
    array = np.asarray(values, dtype=float)
    if last:
        array = np.roll(array, -1, axis=-1)
    if ".components_first." in module:
        array = np.moveaxis(array, -1, 0)
    array.flags.writeable = False
    return array


def check(
    api: ModuleType,
    op: str,
    variant: str,
    monkeypatch: pytest.MonkeyPatch,
) -> bool | pytest.ExceptionInfo[Exception] | list[Any]:
    module = api.__name__
    fn = getattr(api, op)
    jpl = "jpl" in module

    def pack(values: Any) -> tuple[float, ...] | np.ndarray:
        return native(module, values)

    def matches(
        q: Any,
        expected: Any,
        exponent: float | tuple[float, ...] | np.ndarray | None = None,
        atol: float = 3e-14,
    ) -> bool:
        if op in POWERS:
            if exponent is None:
                exponent = (
                    pack((0.5, 0.0, 0.0, 0.0)) if op == "power_quaternion" else 0.5
                )
            result = fn(q, exponent)
        else:
            result = fn(q)
        if module in NUMPY_MODULES:
            assert result.dtype == np.float64
        else:
            cls = api.Quaternion if module.startswith("quatops.types.") else tuple
            assert type(result) is cls
            result = tuple(result)
        assert np.shape(result) == np.shape(expected)
        np.testing.assert_allclose(result, expected, rtol=4e-13, atol=atol)
        return True

    def rejects(
        q: Any,
        error: type[Exception] = ValueError,
    ) -> pytest.ExceptionInfo[Exception]:
        if op == "power_quaternion":
            return pytest.raises(error, fn, q, pack(ONE))
        if op in POWERS:
            return pytest.raises(error, fn, q, 0.5)
        return pytest.raises(error, fn, q)

    if variant == "malformed":
        return rejects((1.0, 2.0, 3.0))
    if variant == "nonfinite":
        return rejects(pack((1.0, 0.0, math.inf, 0.0)))
    if variant == "invalid_exponent":
        bad = (
            (pack((math.nan, 0.0, 0.0, 0.0)), (1.0, 2.0, 3.0))
            if op == "power_quaternion"
            else (math.nan, math.inf)
        )
        return [pytest.raises(ValueError, fn, pack(SAMPLE), v) for v in bad]
    if variant == "zero_exponent":
        exponent = pack(ZERO) if op == "power_quaternion" else 0
        return [matches(pack(q), pack(ONE), exponent) for q in (ZERO, SAMPLE)]
    if variant == "zero_negative":
        return [pytest.raises(ValueError, fn, pack(ZERO), n) for n in (-1, -0.5)]
    if variant == "integer":
        q = pack((0.0, 2.0, 0.0, 0.0))
        return [
            matches(q, pack((0.0, -8.0, 0.0, 0.0)), 3),
            matches(q, pack((0.0, -0.5, 0.0, 0.0)), -1),
        ]
    if variant == "left_product":
        # exp(j * log(i)) is -k in Hamilton and +k in JPL.
        return matches(
            pack((0.0, 1.0, 0.0, 0.0)),
            pack((0.0, 0.0, 0.0, 1.0 if jpl else -1.0)),
            pack((0.0, 0.0, 1.0, 0.0)),
        )
    if variant == "tiny_increment":
        f = math.log1p if op == "log1p" else math.expm1
        return [
            matches(pack((t, 0.0, 0.0, 0.0)), pack((f(t), 0.0, 0.0, 0.0)), atol=0.0)
            for t in (1e-20, -1e-20)
        ]
    if variant == "overflow":
        q = (0.0, 1000.0, 0.0, 0.0) if op in ("sin", "cos") else (1000.0, 0.0, 0.0, 0.0)
        return rejects(pack(q), OverflowError)
    if variant == "singularity":
        return rejects(pack((-1.0, 0.0, 0.0, 0.0)))
    if variant == "pole":
        return [rejects(pack(q), OverflowError) for q in poles(op)]
    if variant == "near_cut":
        return [
            matches(pack(q), pack(reference(op, q, jpl)))
            for q in ((-2.0, 0.0, offset, 0.0) for offset in (-1e-9, 1e-9))
        ]
    if variant in ("compiled_branch", "compiled_pole"):
        return check_dispatch(op, variant, jpl, monkeypatch, pack, matches, rejects)
    if variant in ("batch", "empty", "invalid_batch", "invalid_dtype"):
        values = np.array([SAMPLE, (-2.0, 0.0, 0.0, 0.0)])
        if variant == "invalid_batch":
            values[1, 0] = np.nan
            return rejects(pack(values))
        if variant == "invalid_dtype":
            packed = pack(values)
            assert isinstance(packed, np.ndarray)
            return rejects(packed.astype(complex))
        shape = (2, 0 if variant == "empty" else 3, 4)
        expected = np.array([reference(op, q, jpl) for q in values])
        return matches(
            pack(np.broadcast_to(values[:, None], shape)),
            pack(np.broadcast_to(expected[:, None], shape)),
        )
    if variant in ("broadcast", "incompatible_shapes"):
        bases = pack(np.array([ONE, (4.0, 0.0, 0.0, 0.0)])[:, None])
        powers = pack([(n, 0.0, 0.0, 0.0) for n in (0, 1, 2)])
        if variant == "incompatible_shapes":
            return pytest.raises(ValueError, fn, pack([ONE, ONE]), powers)
        return matches(
            bases,
            pack([[ONE] * 3, [ONE, (4.0, 0.0, 0.0, 0.0), (16.0, 0.0, 0.0, 0.0)]]),
            powers,
        )
    q = {"slice": SAMPLE, "zero": ZERO, "negative_real": (-2.0, 0.0, 0.0, 0.0)}[variant]
    if q == ZERO and op in (*LOGS, "power_quaternion"):
        return rejects(pack(q))
    return matches(pack(q), pack(reference(op, q, jpl)))


def poles(op: str) -> list[tuple[float, ...]]:
    return [
        (0.0, s, 0.0, 0.0) if op == "atan" else (s, 0.0, 0.0, 0.0) for s in (-1.0, 1.0)
    ]


def check_dispatch(
    op: str,
    variant: str,
    jpl: bool,
    monkeypatch: pytest.MonkeyPatch,
    pack: Callable[..., Any],
    matches: Callable[..., Any],
    rejects: Callable[..., Any],
) -> bool:
    if find_spec("numba") is None:
        pytest.skip("Numba unavailable")
    kernel = _numpy._numba_rotation_kernel("algebraic")
    assert kernel is not None
    spy = Mock(wraps=kernel)
    monkeypatch.setitem(_numpy._NUMBA_ROTATION_KERNELS, "algebraic", spy)
    samples = (
        poles(op)
        if variant == "compiled_pole"
        else [(-2.0, 0.0, 0.0, 0.0), (2.0, 0.0, 0.0, 0.0), SAMPLE]
    )
    for n in (127, 128):
        for q in samples:
            values = pack(np.tile(q, (n, 1)))
            if variant == "compiled_pole":
                rejects(values, OverflowError)
            else:
                matches(values, pack(np.tile(reference(op, q, jpl), (n, 1))))
        assert spy.call_count == (0 if n == 127 else len(samples))
    assert kernel.signatures
    assert _numpy._NUMBA_ROTATION_KERNELS["algebraic"] is spy
    return True


@pytest.mark.parametrize("module,requirement", PARAMETERS)
def test_analytic(
    request: pytest.FixtureRequest,
    module: str,
    requirement: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api = import_module(module)
    op, variant = requirement.split(".")
    verified = check(api, op, variant, monkeypatch)
    assert verified
    request.node.user_properties.append(
        ("verified_contract", (requirement, api.__name__))
    )
