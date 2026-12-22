"""Independent active right-handed attitude cases in every native layout."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from importlib import import_module
from types import ModuleType
from typing import Any, Optional, Union

import numpy as np
import pytest
from scipy.linalg import expm
from scipy.spatial.transform import Rotation

from tests.contract_layout import CANONICAL, native
from tests.oracle_support import NUMPY_MODULES

# The first argument is an array. Other inputs can include a scalar time.
# A missing reference value means the operation must reject the input.
Arguments = tuple[Union[np.ndarray, float], ...]
Expected = Union[np.ndarray, float, bool]
Example = tuple[Arguments, Optional[Expected]]

JAC = tuple(
    f"so3_{side}_jacobian{suffix}"
    for side in ("left", "right")
    for suffix in ("", "_inverse")
)
SAMPLES = "integrate_angular_velocity_samples"
STEP = "integrate_angular_velocity"
DERIV = "quaternion_derivative"
SEQ = "make_sign_continuous"
FRAMED = ("boxplus", "boxminus", STEP, SAMPLES, DERIV)
INTERP = ("nlerp", "slerp", "squad")
COMPARE = ("rotation_distance", "rotations_equivalent")
ATTITUDE = (
    *JAC,
    *FRAMED,
    *INTERP,
    *COMPARE,
    SEQ,
    "align_sign",
    "canonicalize",
    "skew_matrix",
    "so3_adjoint",
)


def variants(op: str, batch: bool) -> Iterator[str]:
    yield from ("reference", "malformed", "nonfinite", "zero")
    if batch:
        yield from ("batch", "invalid_batch", "invalid_dtype", "empty")
        if op == SAMPLES:
            yield from ("empty_validation", "mixed_samples")
        if op in (*INTERP, STEP):
            yield "array_time"
    if op in FRAMED:
        yield from ("world", "bad_frame")
    if op in JAC:
        yield from ("tiny", "full_turn", "half_turn")
    if op in INTERP:
        yield from ("extrapolate", "endpoints", "bad_time")
    if op in ("nlerp", "slerp"):
        yield from ("long_arc", "undefined", "bad_shortest", "near_equal")
    if op in (*COMPARE, "nlerp", "slerp", "boxminus"):
        yield "antipodes"
    if op in COMPARE:
        yield "tiny"
    if op == SAMPLES:
        yield from ("left", "single", "timestamps", "bad_method", "sample_count")
    if op == STEP:
        yield from ("negative_dt", "bad_time")
    if op == "rotations_equivalent":
        yield "tolerance"
    if op in ("align_sign", "canonicalize"):
        yield "tie"
    if op == SEQ:
        yield "empty_sequence"


PARAMETERS = [
    (m, f"{op}.{v}")
    for m in CANONICAL
    for op in ATTITUDE
    for v in variants(op, m in NUMPY_MODULES)
]

# Physical Hamilton wxyz coefficients, converted only at the test boundary.
I = np.array([1.0, 0.0, 0.0, 0.0])
Z = np.zeros(4)
R = np.array([0.2, -0.4, 0.7])
A = Rotation.from_rotvec([0.7, 0.1, -0.4])
Q = np.roll(A.as_quat(), 1)
X = np.array([0.0, 1.0, 0.0, 0.0])


def arc(angle: float) -> np.ndarray:
    return np.array([np.cos(angle), 0.0, 0.0, np.sin(angle)])


def matrix_reference(op: str, v: np.ndarray) -> np.ndarray:
    # Integrate exp(t [v]x) from 0 to 1 via a block matrix exponential.
    skew = np.cross(v, np.eye(3)).T
    if op == "skew_matrix":
        return skew
    generator = np.zeros((6, 6))
    generator[:3, :3] = -skew if "right" in op else skew
    generator[:3, 3:] = np.eye(3)
    j = expm(generator)[:3, 3:]
    return np.linalg.inv(j) if op.endswith("inverse") else j


def frame_case(op: str, v: str) -> Example:
    world = v == "world"

    def compose(current: Rotation, delta: np.ndarray) -> Rotation:
        change = Rotation.from_rotvec(delta)
        return change * current if world else current * change

    if op == "boxminus":
        target = np.roll(compose(A, R).as_quat(), 1)
        return (target if v != "antipodes" else -2 * Q, 3 * Q), (
            R if v != "antipodes" else np.zeros(3)
        )
    if op == DERIV:
        # Differentiate the unit increment at zero, retaining the input scale.
        vector = Q[0] * R + np.cross(Q[1:], R) * (-1 if world else 1)
        return (2 * Q, R), np.r_[-Q[1:] @ R, vector]
    if op == SAMPLES:
        rates = np.array([R, [0.5, 0.3, -0.2], [-0.1, 0.5, 0.6]])
        times = np.array([0.0, 0.25, 1.0])
        if v == "single":
            rates, times = rates[:1], times[:1]
        result = A
        for k, dt in enumerate(np.diff(times)):
            omega = rates[k] if v == "left" else rates[k : k + 2].mean(axis=0)
            result = compose(result, dt * omega)
        return (2 * Q, rates, times), np.roll(result.as_quat(), 1)
    dt = -0.3 if v == "negative_dt" else 0.3
    args = (2 * Q, R, dt) if op == STEP else (2 * Q, R)
    return args, np.roll(compose(A, R * dt if op == STEP else R).as_quat(), 1)


def interpolation(op: str, v: str, t: float) -> Example:
    # Coaxial rotations reduce spherical interpolation to signed angle arithmetic.
    if op == "squad":
        angle = 0.6 * t + 2 * t * (1 - t) * (0.2 - 0.5 * t)
        return (I, arc(0.6), arc(0.2), arc(0.3), t), arc(angle)
    angle = 1.0e-9 if v == "near_equal" else 0.6
    if v == "antipodes":
        return (2 * I, -I, t), I
    endpoint = arc(angle)
    args = (2 * I, -3 * endpoint, t)
    if v == "long_arc":
        angle -= np.pi
        endpoint = -endpoint
    if op == "slerp":
        return args, arc(t * angle)
    blend = (1 - t) * I + t * endpoint
    return args, blend / np.linalg.norm(blend)


def example(op: str, v: str) -> Example:
    if op in FRAMED:
        return frame_case(op, v)
    if op in INTERP:
        return interpolation(op, v, 1.25 if v == "extrapolate" else 0.3)
    if op in (*JAC, "skew_matrix"):
        vector = {
            "tiny": R * 1.0e-10,
            "full_turn": np.pi * 2 * X[1:],
            "half_turn": np.pi * X[1:],
            "zero": Z[1:],
        }.get(v, R)
        if v == "full_turn" and op.endswith("inverse"):
            return (vector,), None
        return (vector,), matrix_reference(op, vector)
    if op in COMPARE:
        angle = {"tiny": 1.0e-10, "antipodes": 0.0}.get(v, 0.6)
        return (2 * I, -3 * arc(angle)), (
            2 * angle if op == "rotation_distance" else angle == 0
        )
    if op == "canonicalize":
        return ((-2 * X,), 2 * X) if v == "tie" else ((-2 * Q,), 2 * Q)
    if op == "align_sign":
        return ((-2 * X, I), -2 * X) if v == "tie" else ((-2 * Q, 3 * Q), 2 * Q)
    if op == SEQ:
        return (np.array([-I, 2 * Q, 3 * Q, -I]),), np.array([-I, -2 * Q, -3 * Q, -I])
    assert op == "so3_adjoint"
    return (2 * Q,), A.as_matrix()


def kinds(op: str) -> tuple[str, str]:
    """Return one layout code per argument and one for the result.

    The native fixture adapter uses q for coefficients, v for physical
    vectors, m for matrices and s for scalar values or sample times.
    """
    if op in JAC or op == "skew_matrix":
        return "v", "m"
    if op in COMPARE:
        return "qq", "s"
    return {
        "so3_adjoint": ("q", "m"),
        "boxminus": ("qq", "v"),
        "boxplus": ("qv", "q"),
        STEP: ("qvs", "q"),
        DERIV: ("qv", "q"),
        SAMPLES: ("qvs", "q"),
        "align_sign": ("qq", "q"),
        "slerp": ("qqs", "q"),
        "nlerp": ("qqs", "q"),
        "squad": ("qqqqs", "q"),
    }.get(op, ("q", "q"))


def check(api: ModuleType, op: str, v: str) -> bool:
    module = api.__name__
    batch = module in NUMPY_MODULES
    inputs, output = kinds(op)
    args, expected = example(op, v)
    opts: dict[str, str | bool] = {}
    if v == "world":
        opts["frame"] = "world"
    if v == "left":
        opts["method"] = "left"
    if v == "long_arc":
        opts["shortest"] = False

    def call(values: Sequence[object], **kwargs: object) -> Any:
        assert len(values) == len(inputs)
        packed = [native(module, a, k) for a, k in zip(values, inputs)]
        return getattr(api, op)(*packed, **kwargs)

    def reject(values: Sequence[object], **kwargs: object) -> bool:
        with pytest.raises(ValueError):
            call(values, **kwargs)
        return True

    def match(values: Sequence[object], want: object, **kwargs: object) -> bool:
        got = call(values, **kwargs)
        if batch:
            assert got.dtype == (
                np.bool_ if op == "rotations_equivalent" else np.float64
            )
        elif output == "q":
            cls = api.Quaternion if module.startswith("quatops.types.") else tuple
            items = got if op == SEQ else (got,)
            assert all(type(item) is cls for item in items)
            got = [tuple(item) for item in items] if op == SEQ else tuple(got)
        elif output == "v":
            got = tuple(got)
        target = native(module, want, output)
        assert np.shape(got) == np.shape(target)
        np.testing.assert_allclose(got, target, atol=2e-14, rtol=3e-13)
        return True

    first, *rest = args
    assert isinstance(first, np.ndarray)
    if v == "zero" and inputs[0] == "q":
        zero_args = (np.zeros_like(first), *rest)
        if op in (SEQ, "align_sign", "canonicalize", DERIV):
            return match(zero_args, zero_args[0])
        return reject(zero_args)
    if v == "malformed":
        return reject((first[..., :-1], *rest))
    if v in ("nonfinite", "invalid_batch", "invalid_dtype"):
        bad = first.astype(complex) if v == "invalid_dtype" else first.copy()
        if v == "invalid_batch":
            bad = np.stack([first, bad])
        if v != "invalid_dtype":
            bad.flat[-1] = np.nan
        return reject((bad, *rest))
    if v in ("batch", "empty"):
        shape = (2, 3 if v == "batch" else 0)
        first_shape = (2, 1) if rest else shape
        values: list[np.ndarray | float] = [
            np.broadcast_to(first, first_shape + first.shape)
        ]
        values.extend(
            np.broadcast_to(a, (1, shape[1]) + np.shape(a)) if np.ndim(a) else a
            for a in rest
        )
        assert expected is not None
        target = np.asarray(expected)
        return match(values, np.broadcast_to(target, shape + target.shape))
    if v == "empty_validation":
        empty = (np.empty((0, 4)), *rest)
        return (
            reject(empty, method="right")
            and reject(empty, frame="local")
            and reject((*empty[:2], [0, 1, 1]))
        )
    if v == "mixed_samples":
        rates, times = rest
        assert isinstance(rates, np.ndarray) and isinstance(times, np.ndarray)
        # Different time grids and initial attitudes broadcast independently.
        grids = np.stack([times, 2 * times])
        starts = np.stack([I, Q])[:, None, :]
        results = []
        for start in (Rotation.identity(), A):
            row = []
            for grid in grids:
                current = start
                for dt, rate in zip(np.diff(grid), rates):
                    current = current * Rotation.from_rotvec(rate * dt)
                row.append(np.roll(current.as_quat(), 1))
            results.append(row)
        return match((starts, rates, grids), results, method="left")
    if v == "array_time":
        return reject((*args[:-1], np.array([0.1, 0.2])))
    if v == "bad_frame":
        return reject(args, frame="local")
    if v == "bad_method":
        return reject(args, method="right")
    if v == "bad_time":
        return reject((*args[:-1], np.inf))
    if v == "bad_shortest":
        return reject(args, shortest=1)
    if v == "undefined":
        return reject((I, -I, 0.5), shortest=False)
    if v == "endpoints":
        return all(match(*interpolation(op, v, t)) for t in (0.0, 1.0))
    if v == "tolerance":
        return (
            reject(args, atol=-1.0)
            and match(args, True, atol=1.21)
            and match(args, False, atol=1.19)
        )
    if v == "timestamps":
        return all(
            reject((first, args[1], times))
            for times in ([0, 1, 1], [0, 1, 0.5], [0, 1, np.inf])
        )
    if v == "sample_count":
        assert isinstance(args[1], np.ndarray) and isinstance(args[2], np.ndarray)
        return reject((first, args[1], args[2][:2])) and reject(
            (first, args[1][:0], args[2][:0])
        )
    if v == "empty_sequence":
        return match((first[:0],), first[:0])
    if expected is None:
        return reject(args)
    return match(args, expected, **opts)


@pytest.mark.parametrize("module,requirement", PARAMETERS)
def test_attitude(
    request: pytest.FixtureRequest, module: str, requirement: str
) -> None:
    api = import_module(module)
    assert check(api, *requirement.split("."))
    request.node.user_properties.append(
        ("verified_contract", (requirement, api.__name__))
    )
