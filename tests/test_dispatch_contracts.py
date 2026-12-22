"""Observe public batch dispatch independently of registration and result parity."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from importlib import import_module
from importlib.util import find_spec
from typing import Any

import numpy as np
import pytest

from quatops import _numpy
from tests.contract_layout import native


def workload(module: str, op: str, n: int, variant: str) -> Callable[[], Any]:
    """Build packed sample rows before installing any dispatcher observers."""

    def rows(value: Any, kind: str = "q") -> np.ndarray:
        return native(module, np.tile(value, (n,) + (1,) * np.ndim(value)), kind)

    q = rows([0.8, 0.4, 0.4, 0.2])
    p = rows([0.5, 0.5, -0.5, 0.5])
    v = rows([0.2, 0.3, -0.1], "v")
    fn = getattr(import_module(module), op)
    args: tuple[Any, ...]
    if op.startswith("random_"):
        return lambda: fn(size=n, rng=np.random.default_rng(175))
    if op in ("from_wxyz", "from_hamilton", "from_xyzw"):
        args = (
            rows(
                [0.4, 0.4, 0.2, 0.8] if op == "from_xyzw" else [0.8, 0.4, 0.4, 0.2], "v"
            ),
        )
    elif (
        op
        in (
            "from_euler",
            "from_mrp",
            "from_rotvec",
            "from_rotation_vector",
            "skew_matrix",
        )
        or "jacobian" in op
    ):
        args = (v,)
    elif op in ("from_rotation_matrix", "from_homogeneous_matrix"):
        args = (rows(np.eye(3 if op == "from_rotation_matrix" else 4), "m"),)
    elif op == "from_axis_angle":
        args = (rows([1.0, 0.0, 0.0, 0.4], "v"),)
    elif op == "from_two_vectors":
        args = (v, rows([1.0, 0.0, 0.0], "v"))
    elif op == "align_vectors":
        args = (rows(np.eye(3), "v"), rows(np.eye(3), "v"))
    elif op in ("rotation_mean", "rotation_covariance", "make_sign_continuous"):
        args = (rows([[0.8, 0.4, 0.4, 0.2], [1.0, 0.0, 0.0, 0.0]]),)
    elif op in (
        "rotate",
        "boxplus",
        "quaternion_derivative",
        "swing_twist",
        "to_homogeneous_matrix",
    ):
        args = (q, v)
    elif op == "integrate_angular_velocity_samples":
        args = (q, rows([[0.2, 0.1, 0.0], [0.1, 0.0, 0.3]], "v"), [0.0, 0.25])
    elif op == "integrate_angular_velocity":
        args = (q, v, 0.25)
    elif op in ("nlerp", "slerp"):
        args = (q, p, 0.3)
    elif op == "squad":
        args = (q, p, p, q, 0.3)
    elif op in ("power", "pow_real", "scale"):
        args = (q, 3 if variant == "integer" else 1.25)
    elif op in (
        "align_sign",
        "add",
        "subtract",
        "multiply",
        "divide",
        "dot",
        "commutator",
        "rotation_distance",
        "rotations_equivalent",
        "left_divide",
        "right_divide",
        "power_quaternion",
        "boxminus",
    ):
        args = (q, p)
    else:
        args = (q,)
    return lambda: fn(*args)


def observe(patch: pytest.MonkeyPatch, mode: str) -> tuple[list[str], list[str]]:
    """Track actual kernel calls and successful compiled returns."""
    called = []
    completed = []

    def monitor(
        name: str,
        resolve: Callable[..., Any],
        *args: Any,
    ) -> Callable[..., Any] | None:
        if mode == "absent":
            return None
        kernel = resolve(*args)
        if kernel is None:
            return None

        def run(*values: Any, **kwargs: Any) -> Any:
            called.append(name)
            if mode == "failure":
                raise RuntimeError("injected execution failure")
            value = kernel(*values, **kwargs)
            if getattr(kernel, "nopython_signatures", None) or getattr(
                kernel, "types", None
            ):
                completed.append(name)
            return value

        return run

    regular = _numpy._numba_rotation_kernel
    multiply = _numpy._numba_multiply_kernel
    rotate = _numpy._numba_rotate_kernel
    patch.setattr(
        _numpy, "_numba_rotation_kernel", lambda name: monitor(name, regular, name)
    )
    patch.setattr(
        _numpy, "_numba_multiply_kernel", lambda *a: monitor("multiply", multiply, *a)
    )
    patch.setattr(_numpy, "_numba_rotate_kernel", lambda: monitor("rotate", rotate))
    return called, completed


def dispatch_parameters() -> Iterator[object]:
    from scripts import REGISTRY
    from scripts.behavior_contracts import cases
    from scripts.core_catalog import load_catalog

    for case in cases(load_catalog(), load_catalog(REGISTRY)):
        if case["batch_size"]:
            yield pytest.param(case, id=case["module"] + "-" + case["requirement"])


def compare(actual: Any, expected: Any) -> None:
    if isinstance(expected, tuple):
        assert type(actual) is type(expected)
        assert len(actual) == len(expected)
        for a, b in zip(actual, expected):
            compare(a, b)
        return
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-13)


def isolate_failure(patch: pytest.MonkeyPatch) -> None:
    # Failures evict cached dispatchers. Keep those mutations local to this test.
    from quatops import _numpy_numba_kernels as kernels

    table = dict.fromkeys(_numpy._NUMBA_ROTATION_KERNEL_NAMES, object())
    patch.setattr(kernels, "_NUMBA_ROTATION_CHECKED", True)
    patch.setattr(kernels, "_NUMBA_ROTATION_KERNELS", table)
    patch.setattr(_numpy, "_NUMBA_ROTATION_KERNELS", table)
    patch.setattr(_numpy, "_NUMBA_MULTIPLY_CHECKED", True)
    patch.setattr(
        _numpy,
        "_NUMBA_MULTIPLY",
        dict.fromkeys(_numpy._NUMBA_MULTIPLY_IMPLEMENTATIONS, object()),
    )
    patch.setattr(_numpy, "_NUMBA_CHECKED", True)
    patch.setattr(_numpy, "_NUMBA_ROTATE", object())


@pytest.mark.parametrize("case", list(dispatch_parameters()))
def test_dispatch(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    case: dict[str, str],
) -> None:
    module = case["module"]
    op = case["operation"]
    n = int(case["batch_size"])
    variant = "integer" if "integer" in case["variant"] else "standard"
    names = set(case["kernels"].split())
    run = workload(module, op, n, variant)
    with monkeypatch.context() as patch:
        observe(patch, "absent")
        expected = run()
    if case["route"] == "fallback":
        isolate_failure(monkeypatch)
        called, _ = observe(monkeypatch, "failure")
        compare(run(), expected)
        assert sorted(called) == sorted(names)
        called.clear()
        compare(run(), expected)
        assert not called
    else:
        if names and find_spec("numba") is None:
            pytest.skip("Numba unavailable")
        called, completed = observe(monkeypatch, "compiled")
        workload(module, op, n - 1, variant)()
        below = {op} if case["variant"] == "dispatch_parallel" else set()
        assert set(called) == below and called == completed
        called.clear()
        completed.clear()
        compare(run(), expected)
        assert set(called) == names and called == completed
    request.node.user_properties.append(
        ("verified_contract", (case["requirement"], module))
    )
