"""Cross-operation checks keyed to the public arXiv:1711.02508v1 edition."""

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


def coeff(rotation):
    return np.roll(rotation.as_quat(), 1, axis=-1)


def check_quaternion(name, actual, expected, batch):
    np.testing.assert_allclose(
        actual if batch else tuple(actual),
        native(name, expected, "q"),
        rtol=2e-13,
        atol=2e-14,
    )


@backends
def test_sola_half_angle(name, api, jpl, batch, first):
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
def test_sola_composition(name, api, jpl, batch, first):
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
        def residual(d, operand, left=left, right=right):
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
def test_sola_product_matrices(name, api, jpl, batch, first):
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
def test_sola_local_differentials(name, api, jpl, batch, first):
    """181, 183–187. Differentiate the two local charts independently."""
    h = 1e-5
    r = np.stack([R, S]) if batch else R
    base = Rotation.from_rotvec(r)

    def difference(f):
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
def test_sola_frame_rates(name, api, jpl, batch, first):
    """200–205, 209–210. One trajectory described in two tangent frames."""
    base = Rotation.from_rotvec(R)
    q = native(name, coeff(base), "q")
    body = S
    world = base.apply(body)
    h = 1e-5

    def position(t):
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
def test_sola_fixed_axis(name, api, jpl, batch, first):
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
