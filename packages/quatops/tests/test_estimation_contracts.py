"""Deterministic alignment, estimation and sampling contracts."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from importlib import import_module
from types import ModuleType
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from tests.contract_layout import CANONICAL, native
from tests.oracle_support import NUMPY_MODULES

PAIR = "from_two_vectors"
FIT = "align_vectors"
MEAN = "rotation_mean"
COV = "rotation_covariance"
RANDOM = ("random_rotation", "random_quaternion")
ESTIMATION = (PAIR, FIT, MEAN, COV, *RANDOM)


def variants(op: str, batch: bool) -> Iterator[str]:
    yield "reference"
    if batch:
        yield from ("batch", "empty")
    if op in RANDOM:
        yield from ("stream", "bad_rng", "bad_draw")
        if batch:
            yield from ("bad_size", "wrong_shape", "integer_size")
        return
    yield from ("zero", "nonfinite", "malformed")
    if batch:
        yield from ("invalid_batch", "invalid_dtype")
    if op == PAIR:
        yield from ("parallel", "opposite", "near_opposite")
    else:
        if batch:
            yield "weight_rows"
        yield from ("weighted", "bad_weights", "no_samples")
    if op == FIT:
        yield from ("ambiguous", "rescale")
    if op == MEAN:
        yield from ("intrinsic", "iteration_limit", "bad_options")
    if op == COV:
        yield from ("world", "explicit", "bad_frame", "zero_mean")


PARAMETERS = [
    (m, f"{op}.{v}")
    for m in CANONICAL
    for op in ESTIMATION
    for v in variants(op, m in NUMPY_MODULES)
]


def matches(api: ModuleType, actual: Any, want: Any, kind: str = "q") -> bool:
    if api.__name__ in NUMPY_MODULES:
        assert actual.dtype == np.float64
    elif kind == "q":
        cls = api.Quaternion if api.__name__.startswith("quatops.types.") else tuple
        assert type(actual) is cls
        actual = tuple(actual)
    target = native(api.__name__, want, kind)
    assert np.shape(actual) == np.shape(target)
    np.testing.assert_allclose(actual, target, atol=4e-13, rtol=3e-13)
    return True


def sampling(
    api: ModuleType,
    fn: Callable[..., Any],
    v: str,
) -> bool | pytest.ExceptionInfo[Exception]:
    batch = api.__name__ in NUMPY_MODULES
    if v == "bad_rng":
        return pytest.raises(ValueError, fn, rng=object())
    if v == "bad_draw":
        for bad in (-0.1, 1.0, np.nan, np.inf):
            rng = Mock()
            rng.random.return_value = [0.2, 0.3, bad] if batch else bad
            with pytest.raises(ValueError):
                fn(rng=rng)
        return True
    if v == "bad_size":
        for bad_size in (True, -1, (2, -1), (2, 0.5)):
            with pytest.raises(ValueError):
                fn(size=bad_size)
        return True
    if v == "wrong_shape":
        rng = Mock()
        rng.random.return_value = np.ones(3) * 0.1
        return pytest.raises(ValueError, fn, size=2, rng=rng)
    if v == "reference":
        # Quarter phase for x and half phase for w force a negative scalar.
        rng = Mock()
        draws = [0.25, 0.25, 0.5]
        if batch:
            rng.random.return_value = draws
        else:
            rng.random.side_effect = draws
        result = fn(rng=rng)
        assert rng.random.call_count == (1 if batch else 3)
        return matches(api, result, [-0.5, np.sqrt(0.75), 0.0, 0.0])
    sizes: dict[str, tuple[int, int] | int] = {"batch": (2, 3), "empty": (0, 2), "integer_size": 5}
    size = sizes.get(v)
    opts = {"size": size} if batch else {}
    shape = (size,) if isinstance(size, int) else size or ()

    def draw() -> Any:
        return fn(rng=np.random.default_rng(73), **opts)

    first = draw()
    np.testing.assert_array_equal(
        first if batch else tuple(first), draw() if batch else tuple(draw())
    )
    u, a, b = np.moveaxis(np.random.default_rng(73).random(shape + (3,)), -1, 0)
    expected = np.stack(
        [
            np.sqrt(u) * np.cos(2 * np.pi * b),
            np.sqrt(1 - u) * np.sin(2 * np.pi * a),
            np.sqrt(1 - u) * np.cos(2 * np.pi * a),
            np.sqrt(u) * np.sin(2 * np.pi * b),
        ],
        axis=-1,
    )
    return matches(api, first, expected)


def wxyz(rot: Rotation) -> np.ndarray:
    return np.roll(rot.as_quat(), 1, axis=-1)


def canonical(rot: Rotation) -> np.ndarray:
    # These estimates are strictly inside the principal half-turn boundary.
    q = wxyz(rot)
    return -q if q[0] < 0 else q


def reference(
    op: str,
    v: str,
) -> tuple[tuple[np.ndarray, ...], dict[str, Any], np.ndarray]:
    if op == PAIR:
        angle = {"parallel": 0.0, "opposite": np.pi, "near_opposite": np.pi - 1e-7}.get(
            v, np.pi / 2
        )
        rot = Rotation.from_rotvec([0.0, 0.0, angle])
        target = (
            np.array([-1.0, 0.0, 0.0])
            if v == "opposite"
            else rot.apply([1.0, 0.0, 0.0])
        )
        return (np.array([2.0, 0.0, 0.0]), 3 * target), {}, wxyz(rot)
    weights = (
        np.array([1.0, 3.0, 0.0])
        if v in ("weighted", "intrinsic", "iteration_limit")
        else None
    )
    opts: dict[str, Any] = {} if weights is None else {"weights": weights}
    base = Rotation.from_rotvec([0.6, -0.1, 0.3])
    if op == FIT:
        src = np.diag([1.0, 2.0, 3.0])
        dst = base.apply(src)
        dst[1, 0] += 0.15
        fit = Rotation.align_vectors(dst, src, weights=weights)[0]
        if v == "rescale":
            src, dst = src * 1.0e130, dst * 1.0e110
        return (src, dst), opts, canonical(fit)
    angles = np.array([-0.4, 0.6, 0.2])
    samples = base * Rotation.from_rotvec(np.outer(angles, [1.0, 0.0, 0.0]))
    coefficients = wxyz(samples) * np.array([2.0, -3.0, 0.5])[:, None]
    center = samples.mean(weights=weights)
    if op == MEAN:
        if v in ("intrinsic", "iteration_limit"):
            opts["method"] = "intrinsic"
            center = base * Rotation.from_rotvec(
                [np.average(angles, weights=weights), 0.0, 0.0]
            )
        return (coefficients,), opts, canonical(center)
    if v in ("world", "explicit"):
        center = base
        opts["mean"] = 2 * wxyz(base)
    if v == "world":
        opts["frame"] = "world"
        errors = (samples * center.inv()).as_rotvec()
    else:
        errors = (center.inv() * samples).as_rotvec()
    covariance = np.average(
        errors[:, :, None] * errors[:, None, :], axis=0, weights=weights
    )
    return (coefficients,), opts, covariance


def check(
    api: ModuleType,
    op: str,
    v: str,
) -> bool | pytest.ExceptionInfo[Exception] | list[Any]:
    module = api.__name__
    fn = getattr(api, op)
    if op in RANDOM:
        return sampling(api, fn, v)
    args, opts, expected = reference(op, v)
    kind = "v" if op in (FIT, PAIR) else "q"

    def call(values: tuple[np.ndarray, ...], **kwargs: Any) -> Any:
        if "mean" in kwargs:
            kwargs["mean"] = native(module, kwargs["mean"], "q")
        return fn(*(native(module, x, kind) for x in values), **kwargs)

    def reject(values: tuple[np.ndarray, ...], **kwargs: Any) -> bool:
        with pytest.raises(ValueError):
            call(values, **kwargs)
        return True

    first, *rest = args
    if v == "zero":
        return reject((np.zeros_like(first), *rest))
    if v == "malformed":
        return reject((first[..., :-1], *rest))
    if v == "invalid_dtype":
        return reject((first.astype(complex), *rest))
    if v in ("nonfinite", "invalid_batch"):
        bad = np.stack([first, first]) if v == "invalid_batch" else first.copy()
        bad.flat[-1] = np.inf
        return reject((bad, *rest))
    if v == "no_samples":
        return reject(tuple(a[:0] for a in args))
    if v == "ambiguous":
        line = np.tile([1.0, 0.0, 0.0], (3, 1))
        return reject((line, line))
    if v == "bad_weights":
        return all(
            reject(args, weights=w)
            for w in ([1.0, 2.0], [1.0, -1.0, 1.0], [0.0] * 3, [1.0, np.nan, 1.0])
        )
    if v == "bad_options":
        return (
            reject(args, method="other")
            and reject(args, method="intrinsic", tolerance=0.0)
            and reject(args, method="intrinsic", max_iterations=0)
        )
    if v == "iteration_limit":
        return pytest.raises(RuntimeError, call, args, **opts, max_iterations=1)
    if v == "bad_frame":
        return reject(args, frame="other")
    if v == "zero_mean":
        return reject(args, mean=np.zeros(4))
    if v == "weight_rows":
        _, weighted_options, weighted = reference(op, "weighted")
        opts["weights"] = np.stack([np.ones(3), weighted_options["weights"]])
        args = (np.broadcast_to(first, (2, 2) + first.shape), *rest)
        expected = np.broadcast_to(
            np.stack([expected, weighted]), (2, 2) + expected.shape
        )
    if v in ("batch", "empty"):
        shape = (2, 3 if v == "batch" else 0)
        args = (np.broadcast_to(first, shape + first.shape), *rest)
        expected = np.broadcast_to(expected, shape + expected.shape)
    output = "m" if op == COV else "q"
    if v == "weighted":
        matches(api, call(args, weights=opts["weights"] * 1e100), expected, output)
    return matches(api, call(args, **opts), expected, output)


@pytest.mark.parametrize("module,requirement", PARAMETERS)
def test_estimation(
    request: pytest.FixtureRequest, module: str, requirement: str
) -> None:
    api = import_module(module)
    assert check(api, *requirement.split("."))
    request.node.user_properties.append(
        ("verified_contract", (requirement, api.__name__))
    )
