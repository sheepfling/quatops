"""Mixed-scale rotations checked against exact rational arithmetic."""

from __future__ import annotations

import math
from collections.abc import Iterable
from fractions import Fraction
from types import ModuleType

import numpy as np
import pytest

from quatops import dataclass, namedtuple, scalar
from quatops.numpy.hamilton import wxyz as array


def exact_rotate(q: Iterable[float], v: Iterable[float]) -> tuple[float, ...]:
    """Return correctly rounded float components of q*(0,v)*q^-1.

    Fraction.from_float preserves the actual binary inputs, including subnormals.
    """
    w, x, y, z = (Fraction.from_float(float(component)) for component in q)
    vx, vy, vz = (Fraction.from_float(float(component)) for component in v)
    d = w*w + x*x + y*y + z*z
    rows = (
        (w*w+x*x-y*y-z*z, 2*(x*y-w*z), 2*(x*z+w*y)),
        (2*(x*y+w*z), w*w-x*x+y*y-z*z, 2*(y*z-w*x)),
        (2*(x*z-w*y), 2*(y*z+w*x), w*w-x*x-y*y+z*z),
    )
    return tuple(float(sum(c*t for c, t in zip(row, (vx, vy, vz))) / d) for row in rows)


def backends() -> list[ModuleType]:
    modules = [scalar, namedtuple, dataclass]
    if array is not None:
        modules.append(array)
    return modules


class RotationPrecisionTests:
    def assert_close(
        self,
        actual: Iterable[float],
        expected: Iterable[float],
        rel_tol: float = 3e-15,
        abs_tol: float = 0.0,
    ) -> None:
        for value, reference in zip(actual, expected):
            np.testing.assert_allclose(value, reference, rtol=rel_tol, atol=abs_tol)

    def test_identity_sign_and_permutation_preserve_mixed_scales(self) -> None:
        tiny = math.nextafter(0.0, 1.0)
        v = (1e308, 1e-308, tiny)
        # Identity, half-turn around x, quarter-turn around z, cyclic permutation.
        quaternions = ((1, 0, 0, 0), (0, 1, 0, 0), (1, 0, 0, 1), (1, 1, 1, 1))
        for backend in backends():
            for q in quaternions:
                expected = exact_rotate(q, v)
                actual = tuple(backend.rotate(q, v))
                assert actual == expected

    def test_generic_rotation_matches_exact_rational_reference(self) -> None:
        # Positive and negative finite outputs on unrelated magnitude scales.
        cases = (
            ((1, 2, 3, 4), (8e307, -1e308, 1e-200)),
            ((-2, -1, 0, 1), (1.5e308, 1.5e308, 1.5e308)),
            ((2, -3, 5, 7), (1.25e-200, -4.5e-199, 8e-201)),
        )
        for backend in backends():
            for q, v in cases:
                self.assert_close(backend.rotate(q, v), exact_rotate(q, v))

    def test_large_cancellation_preserves_small_residual(self) -> None:
        # Exact first coordinate is -1e-308 after cancellation of 1e308 terms.
        # All other coordinates remain representable, too.
        q = (-2, -1, 0, 1)
        v = (1e308, -1e308, 3e-308)
        expected = exact_rotate(q, v)
        for backend in backends():
            self.assert_close(backend.rotate(q, v), expected)

    def test_true_result_overflow_is_reported(self) -> None:
        q = (-2, -1, 0, 1)
        v = (1.7e308, -1.7e308, -1.7e308)
        with pytest.raises(OverflowError):
            exact_rotate(q, v)
        for backend in backends():
            with pytest.raises(OverflowError):
                backend.rotate(q, v)

    def test_numpy_broadcast_readonly_inputs_and_error_setting(self) -> None:
        q = np.array([[[1., 0, 0, 0]], [[1, 0, 0, 1]]])
        v = np.array([[[1e308, 1e-308, 0], [-1e-308, 1e308, 1e-300]]])
        q_saved, v_saved = q.copy(), v.copy()
        q.flags.writeable = False
        v.flags.writeable = False
        previous = np.seterr(all='raise')
        try:
            before = np.geterr().copy()
            result = array.rotate(q, v)
            assert np.geterr() == before
            assert result.shape == (2, 2, 3)
            for i in range(2):
                for j in range(2):
                    np.testing.assert_array_equal(result[i, j], exact_rotate(q[i, 0], v[0, j]))
            np.testing.assert_array_equal(q, q_saved)
            np.testing.assert_array_equal(v, v_saved)
        finally:
            np.seterr(**previous)
