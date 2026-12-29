"""Cross-operation checks keyed to the public arXiv:1711.02508v1 edition."""

from __future__ import annotations

from collections.abc import Callable
from types import ModuleType
from typing import Any

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from tests.contract_layout import native
from tests.oracle_support import BACKENDS, matrices_to_trailing

backends = pytest.mark.parametrize(
    "name,api,jpl,batch,first", BACKENDS, ids=[b[0] for b in BACKENDS]
)
# Two nonparallel rotation vectors in an active right-handed frame.
R = np.array([0.3, -0.7, 0.5])
S = np.array([-0.1, 0.4, 0.8])


def coeff(rotation: Rotation) -> np.ndarray:
    return np.roll(rotation.as_quat(), 1, axis=-1)


def check_quaternion(name: str, actual: Any, expected: Any, batch: bool) -> None:
    np.testing.assert_allclose(
        actual if batch else tuple(actual),
        native(name, expected, "q"),
        rtol=2e-13,
        atol=2e-14,
    )


@backends
def test_sola_half_angle(
    name: str, api: ModuleType, jpl: bool, batch: bool, first: bool
) -> None:
    """98, 101, 104. The principal physical log needs a hemisphere choice."""
    for r in (R, S):
        pure = np.r_[0.0, r / 2]
        q = coeff(Rotation.from_rotvec(r))
        check_quaternion(name, api.exp(native(name, pure, "q")), q, batch)
        check_quaternion(name, api.from_rotvec(native(name, r, "v")), q, batch)
        check_quaternion(name, api.log(native(name, q, "q")), pure, batch)
        for sign in (1, -1):
            value = api.to_rotvec(native(name, sign * q, "q"))
            np.testing.assert_allclose(
                value if batch else tuple(value), r, atol=2e-14, rtol=2e-13
            )
        # The algebraic log retains the input sign, even for the same attitude.
        other = pure.copy()
        other[1:] -= np.pi * r / np.linalg.norm(r)
        check_quaternion(name, api.log(native(name, -q, "q")), other, batch)


@backends
def test_sola_composition(
    name: str, api: ModuleType, jpl: bool, batch: bool, first: bool
) -> None:
    """119–121, 123, 189. Compose noncommuting active rotations in both orders."""
    a, b = Rotation.from_rotvec(R), Rotation.from_rotvec(S)
    for left, right in ((a, b), (b, a)):
        p = native(name, coeff(left), "q")
        q = native(name, -coeff(right), "q")
        product = api.multiply(p, q)
        check_quaternion(name, product, -coeff(left * right), batch)
        for value, expected in (
            (q, right.as_matrix()),
            (product, (left * right).as_matrix()),
            (api.conjugate(p), left.as_matrix().T),
        ):
            np.testing.assert_allclose(
                api.to_rotation_matrix(value), expected, atol=2e-14, rtol=2e-13
            )

        # Section 4.3.5 measures both input and output increments on the right.
        def residual(
            d: np.ndarray,
            operand: int,
            left: Rotation = left,
            right: Rotation = right,
        ) -> np.ndarray:
            delta = Rotation.from_rotvec(d)
            x, y = (left * delta, right) if operand == 0 else (left, right * delta)
            out = api.multiply(native(name, coeff(x), "q"), native(name, coeff(y), "q"))
            actual = Rotation.from_matrix(api.to_rotation_matrix(out))
            return ((left * right).inv() * actual).as_rotvec()

        h = 1e-5
        for operand, jac in enumerate((right.as_matrix().T, np.eye(3))):
            derivative = np.column_stack(
                [
                    (residual(d, operand) - residual(-d, operand)) / (2 * h)
                    for d in h * np.eye(3)
                ]
            )
            np.testing.assert_allclose(derivative, jac, atol=1e-10, rtol=1e-9)


@backends
def test_sola_product_matrices(
    name: str, api: ModuleType, jpl: bool, batch: bool, first: bool
) -> None:
    """22, 136–139. Restrict quaternion sandwich action to pure vectors."""
    p, q = (native(name, coeff(Rotation.from_rotvec(r)), "q") for r in (R, S))
    left = np.asarray(api.to_left_matrix(p))
    right = np.asarray(api.to_right_matrix(q))
    for matrix in (left, right):
        np.testing.assert_allclose(matrix.T @ matrix, np.eye(4), atol=2e-14)
        np.testing.assert_allclose(np.linalg.det(matrix), 1.0, atol=2e-14, rtol=0.0)
    np.testing.assert_allclose(left @ right, right @ left, atol=2e-14)
    sandwich = left @ api.to_right_matrix(api.conjugate(p))
    # The scalar coordinate stays fixed in the native coefficient order.
    expected = np.eye(4)
    scalar_last = name.endswith(".xyzw") if batch else jpl
    vector = slice(0, 3) if scalar_last else slice(1, 4)
    expected[vector, vector] = Rotation.from_rotvec(R).as_matrix()
    np.testing.assert_allclose(sandwich, expected, atol=2e-14, rtol=2e-13)


@backends
def test_sola_local_differentials(
    name: str, api: ModuleType, jpl: bool, batch: bool, first: bool
) -> None:
    """181, 183–187. Differentiate the two local charts independently."""
    h = 1e-5
    r = np.stack([R, S]) if batch else R
    base = Rotation.from_rotvec(r)

    def difference(f: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
        return np.stack([(f(d) - f(-d)) / (2 * h) for d in h * np.eye(3)], axis=-1)

    # Both test rotations are strictly inside the principal logarithm branch.
    right = difference(lambda d: (base.inv() * Rotation.from_rotvec(r + d)).as_rotvec())
    inverse = difference(lambda d: (base * Rotation.from_rotvec(d)).as_rotvec())
    for fn, expected in (
        (api.so3_right_jacobian, right),
        (api.so3_right_jacobian_inverse, inverse),
    ):
        result = matrices_to_trailing(fn(native(name, r, "v")), first)
        np.testing.assert_allclose(result, expected, atol=1e-10, rtol=1e-9)


@backends
def test_sola_frame_rates(
    name: str, api: ModuleType, jpl: bool, batch: bool, first: bool
) -> None:
    """200–205, 209–210. One trajectory described in two tangent frames."""
    base = Rotation.from_rotvec(R)
    q = native(name, coeff(base), "q")
    body = S
    world = base.apply(body)
    h = 1e-5

    def position(t: float) -> np.ndarray:
        return coeff(base * Rotation.from_rotvec(body * t))

    expected = (position(h) - position(-h)) / (2 * h)
    for frame, rate in (("body", body), ("world", world)):
        dq = api.quaternion_derivative(q, native(name, rate, "v"), frame=frame)
        np.testing.assert_allclose(
            dq if batch else tuple(dq),
            native(name, expected, "q"),
            atol=2e-11,
            rtol=1e-9,
        )
        inv = api.conjugate(q)
        recovered = api.multiply(inv, dq) if frame == "body" else api.multiply(dq, inv)
        check_quaternion(name, recovered, np.r_[0.0, rate / 2], batch)
        updated = api.boxplus(q, native(name, rate * 0.25, "v"), frame=frame)
        check_quaternion(name, updated, position(0.25), batch)


@backends
def test_sola_fixed_axis(
    name: str, api: ModuleType, jpl: bool, batch: bool, first: bool
) -> None:
    """228–229. Integrate a linear speed analytically on a fixed body axis."""
    base = Rotation.from_rotvec(R)
    axis = S / np.linalg.norm(S)
    times = np.array([0.0, 0.15, 0.5, 1.25])
    rates = (0.4 + 0.6 * times[:, None]) * axis
    actual = api.integrate_angular_velocity_samples(
        native(name, coeff(base), "q"),
        native(name, rates, "v"),
        times,
        frame="body",
        method="midpoint",
    )
    angle = 0.4 * times[-1] + 0.3 * times[-1] ** 2
    check_quaternion(
        name, actual, coeff(base * Rotation.from_rotvec(angle * axis)), batch
    )


def product(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Hamilton product of two scalar-first reference arrays, (12–16)."""
    a, b = p[1:], q[1:]
    return np.r_[p[0] * q[0] - a @ b, p[0] * b + q[0] * a + np.cross(a, b)]


@backends
def test_sola_components(
    name: str, api: ModuleType, jpl: bool, batch: bool, first: bool
) -> None:
    """1–11, 144–146. Change algebra separately from storage order."""
    p, q, r = np.r_[1.2, R], np.r_[-0.8, S], np.r_[0.0, S - R]
    a, b, c = (native(name, x, "q") for x in (p, q, r))
    sign = -1 if jpl else 1
    raw = np.r_[p[0], sign * R]
    np.testing.assert_allclose(api.scalar_part(a), p[0])
    np.testing.assert_allclose(tuple(api.vector_part(a)), raw[1:])
    np.testing.assert_allclose(tuple(api.to_wxyz(a)), raw)
    check_quaternion(name, api.from_wxyz(raw), p, batch)
    for value in (api.add(a, b), api.add(b, a)):
        check_quaternion(name, value, p + q, batch)
    for value in (api.add(a, api.add(b, c)), api.add(api.add(a, b), c)):
        check_quaternion(name, value, p + q + r, batch)
    # Use positive i,j coefficients in each algebra, so i*j is ±k.
    i, j, k = (native(name, np.r_[0.0, sign * axis], "q") for axis in np.eye(3))
    np.testing.assert_allclose(tuple(api.multiply(i, j)), sign * np.asarray(k))
    if jpl:
        check_quaternion(name, api.from_hamilton(p), p, batch)
        np.testing.assert_allclose(tuple(api.to_hamilton(a)), p)


@backends
def test_sola_products(
    name: str, api: ModuleType, jpl: bool, batch: bool, first: bool
) -> None:
    """12–21, 23–36. Include non-unit factors and pure vectors."""
    for p, q in ((np.r_[1.2, R], np.r_[-0.8, S]), (np.r_[0.0, R], np.r_[0.0, S])):
        a, b = native(name, p, "q"), native(name, q, "q")
        pq = product(p, q)
        ab = api.multiply(a, b)
        for out in (
            ab,
            api.to_left_matrix(a) @ np.asarray(b),
            api.to_right_matrix(b) @ np.asarray(a),
        ):
            check_quaternion(name, out, pq, batch)
        np.testing.assert_allclose(np.asarray(api.skew_matrix(R)) @ S, np.cross(R, S))
        check_quaternion(
            name, api.commutator(a, b), np.r_[0.0, 2 * np.cross(R, S)], batch
        )
        conj = p * [1, -1, -1, -1]
        check_quaternion(name, api.conjugate(a), conj, batch)
        for out in (
            api.conjugate(ab),
            api.multiply(api.conjugate(b), api.conjugate(a)),
        ):
            check_quaternion(name, out, pq * [1, -1, -1, -1], batch)
        np.testing.assert_allclose(api.norm_squared(a), p @ p)
        np.testing.assert_allclose(api.norm(a), np.linalg.norm(p))
        np.testing.assert_allclose(api.norm(ab), np.linalg.norm(p) * np.linalg.norm(q))
        check_quaternion(
            name, api.multiply(a, api.conjugate(a)), np.r_[p @ p, 0.0, 0.0, 0.0], batch
        )
        inv = api.inverse(a)
        check_quaternion(name, inv, conj / (p @ p), batch)
        for out in (api.multiply(a, inv), api.multiply(inv, a)):
            check_quaternion(name, out, np.array([1.0, 0.0, 0.0, 0.0]), batch)
        check_quaternion(name, api.normalize(a), p / np.linalg.norm(p), batch)


@backends
def test_sola_polar(
    name: str, api: ModuleType, jpl: bool, batch: bool, first: bool
) -> None:
    """37–53. Evaluate powers in the complex plane spanned by 1 and u."""
    theta = np.linalg.norm(R)
    axis = R / theta

    def polar(angle: float) -> np.ndarray:
        return np.r_[np.cos(angle), axis * np.sin(angle)]

    pure = native(name, np.r_[0.0, R], "q")
    for n in range(1, 5):
        check_quaternion(
            name, api.power(pure, n), theta**n * polar(n * np.pi / 2), batch
        )
    for real in (0.0, 0.7):
        mag = np.exp(real)
        x = native(name, np.r_[real, R], "q")
        q = native(name, mag * polar(theta), "q")
        check_quaternion(name, api.exp(x), mag * polar(theta), batch)
        check_quaternion(name, api.log(q), np.r_[real, R], batch)
        for t in (-0.5, 0.3, 1.7):
            for fn in (api.pow_real, api.power):
                check_quaternion(name, fn(q, t), mag**t * polar(t * theta), batch)


@backends
def test_sola_rotation_action(
    name: str, api: ModuleType, jpl: bool, batch: bool, first: bool
) -> None:
    """54, 58–62, 73–88, 107–118, 170, 206. Independent Rodrigues formula."""
    axis = R / np.linalg.norm(R)
    x, y, z = axis
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    for angle in (0.0, np.linalg.norm(R), np.pi):
        mat = np.eye(3) + np.sin(angle) * skew + (1 - np.cos(angle)) * (skew @ skew)
        q = np.r_[np.cos(angle / 2), axis * np.sin(angle / 2)]
        value = api.from_rotvec(native(name, angle * axis, "v"))
        check_quaternion(name, value, q, batch)
        actual = np.asarray(api.to_rotation_matrix(value))
        np.testing.assert_allclose(actual, mat, atol=2e-14)
        np.testing.assert_allclose(actual.T @ actual, np.eye(3), atol=2e-14)
        np.testing.assert_allclose(np.linalg.det(actual), 1.0, rtol=2e-14)
        restored = api.from_rotation_matrix(mat)
        r = np.asarray(tuple(api.to_rotvec(restored)))
        np.testing.assert_allclose(np.linalg.norm(r), angle, atol=2e-14)
        np.testing.assert_allclose(Rotation.from_rotvec(r).as_matrix(), mat, atol=2e-14)
        for v in (S, S / np.linalg.norm(S)):
            sandwich = product(product(q, np.r_[0.0, v]), q * [1, -1, -1, -1])
            rotated = tuple(api.rotate(value, native(name, v, "v")))
            np.testing.assert_allclose(rotated, sandwich[1:], atol=2e-14)
            np.testing.assert_allclose(rotated, mat @ v, atol=2e-14)
        h = 1e-5
        derivative = np.column_stack(
            [
                (
                    np.array(tuple(api.rotate(value, S + d)))
                    - np.array(tuple(api.rotate(value, S - d)))
                )
                / (2 * h)
                for d in h * np.eye(3)
            ]
        )
        np.testing.assert_allclose(derivative, actual, atol=3e-11, rtol=1e-10)


@backends
def test_sola_small_angle(
    name: str, api: ModuleType, jpl: bool, batch: bool, first: bool
) -> None:
    """50, 105–106. Cubic Taylor approximation around positive identity."""
    v = 1e-4 * R
    w = np.sqrt(1 - v @ v)
    q = native(name, np.r_[w, v], "q")
    approx = (v / w) * (1 - v @ v / (3 * w * w))
    check_quaternion(name, api.log(q), np.r_[0.0, approx], batch)
    np.testing.assert_allclose(
        tuple(api.to_rotvec(q)), 2 * approx, rtol=2e-14, atol=1e-19
    )


@backends
def test_sola_slerp(
    name: str, api: ModuleType, jpl: bool, batch: bool, first: bool
) -> None:
    """124–135. Sine weights on S³ with and without hemisphere alignment."""
    p, q = (coeff(Rotation.from_rotvec(r)) for r in (R, S))
    for endpoint, shortest in ((q, True), (-q, True), (-q, False)):
        target = -endpoint if shortest and p @ endpoint < 0 else endpoint
        angle = np.arccos(p @ target)
        for t in (0.0, 0.25, 0.6, 1.0):
            expected = (
                np.sin((1 - t) * angle) * p + np.sin(t * angle) * target
            ) / np.sin(angle)
            actual = api.slerp(
                native(name, p, "q"), native(name, endpoint, "q"), t, shortest=shortest
            )
            check_quaternion(name, actual, expected, batch)


@backends
def test_sola_perturbations(
    name: str, api: ModuleType, jpl: bool, batch: bool, first: bool
) -> None:
    """157–162, 190–195. Compare both operators to independent group products."""
    base = Rotation.from_rotvec(R)
    q = native(name, coeff(base), "q")
    for delta in (S, 1e-5 * S):
        inc = Rotation.from_rotvec(delta)
        for frame, result in (("body", base * inc), ("world", inc * base)):
            plus = api.boxplus(q, native(name, delta, "v"), frame=frame)
            check_quaternion(name, plus, coeff(result), batch)
            minus = api.boxminus(native(name, coeff(result), "q"), q, frame=frame)
            np.testing.assert_allclose(tuple(minus), delta, atol=2e-14, rtol=2e-13)


@backends
def test_sola_rate_steps(
    name: str, api: ModuleType, jpl: bool, batch: bool, first: bool
) -> None:
    """68–72, 99–100, 196–199, 215, 218–219. Ordered nonparallel steps."""
    base = Rotation.from_rotvec(S)
    p = coeff(base)
    q = native(name, p, "q")
    times = np.array([0.0, 0.1, 0.45, 0.6])
    rates = np.stack([R, S, R - S, -R])
    dq = api.quaternion_derivative(q, native(name, R, "v"), frame="body")
    check_quaternion(name, dq, product(p, np.r_[0.0, R]) / 2, batch)
    for method in ("left", "midpoint"):
        expected = base
        for i, dt in enumerate(np.diff(times)):
            rate = rates[i] if method == "left" else (rates[i] + rates[i + 1]) / 2
            delta = dt * rate
            inc = Rotation.from_rotvec(delta)
            check_quaternion(
                name, api.from_rotvec(native(name, delta, "v")), coeff(inc), batch
            )
            step = api.integrate_angular_velocity(
                native(name, coeff(expected), "q"),
                native(name, rate, "v"),
                dt,
                frame="body",
            )
            expected = expected * inc
            check_quaternion(name, step, coeff(expected), batch)
        actual = api.integrate_angular_velocity_samples(
            q, native(name, rates, "v"), times, method=method, frame="body"
        )
        check_quaternion(name, actual, coeff(expected), batch)


@backends
def test_sola_frame_direction(
    name: str, api: ModuleType, jpl: bool, batch: bool, first: bool
) -> None:
    """156. Same written wxyz gives opposite maps when the algebra flips."""
    # A 120-degree turn about (1,1,1) cyclically permutes the axes.
    h = (0.5, 0.5, 0.5, 0.5)
    local_to_global = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]])
    raw = api.from_wxyz(h)
    expected = local_to_global.T if jpl else local_to_global
    np.testing.assert_allclose(api.to_rotation_matrix(raw), expected, atol=1e-14)
    if jpl:
        fixed = api.from_hamilton(h)
        np.testing.assert_allclose(api.to_rotation_matrix(fixed), local_to_global, atol=1e-14)
        np.testing.assert_array_equal(tuple(api.to_hamilton(raw)), (0.5, -0.5, -0.5, -0.5))
