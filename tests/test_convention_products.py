"""Concrete products in familiar scalar/vector notation for both algebras."""

from __future__ import annotations

from types import ModuleType

import numpy as np
import pytest

from quatops.hamilton import scalar as hamilton
from quatops.jpl import scalar as jpl
from tests.oracle_support import BACKENDS, orient_vectors


class TestConventionProducts:
    def test_hamilton_product(self) -> None:
        # (1 + 2i + 3j + 4k) * (5 + 6i + 7j + 8k)
        lhs = hamilton.from_wxyz((1, 2, 3, 4))
        rhs = hamilton.from_wxyz((5, 6, 7, 8))

        # Hamilton: i*j = k, j*k = i, k*i = j.
        np.testing.assert_allclose(
            hamilton.to_wxyz(hamilton.multiply(lhs, rhs)),
            (-60, 12, 30, 24),
            rtol=0,
            atol=0,
        )

    def test_jpl_product(self) -> None:
        # The same written components, interpreted in JPL's negative-cross algebra.
        lhs = jpl.from_wxyz((1, 2, 3, 4))
        rhs = jpl.from_wxyz((5, 6, 7, 8))

        # JPL: i*j = -k, j*k = -i, k*i = -j.
        np.testing.assert_allclose(
            jpl.to_wxyz(jpl.multiply(lhs, rhs)),
            (-60, 20, 14, 32),
            rtol=0,
            atol=0,
        )


@pytest.mark.parametrize(
    "api,batch,first",
    [
        pytest.param(api, batch, first, id=name)
        for name, api, is_jpl, batch, first in BACKENDS
        if is_jpl
    ],
)
def test_flipped_coefficients_and_fixed_action(
    api: ModuleType,
    batch: bool,
    first: bool,
) -> None:
    """Sommer (2) flips raw operands. Conversion at fixed action keeps order."""
    z = (1, 0, 0, 1)
    x = (1, 1, 0, 0)
    pairs = [(z, x), (x, z)] if batch else [(z, x)]

    def layout(
        values: list[tuple[float, float, float, float]],
    ) -> tuple[float, float, float, float] | np.ndarray:
        if not batch:
            return values[0]
        return orient_vectors(np.array(values, dtype=float), first)

    p = layout([a for a, _ in pairs])
    q = layout([b for _, b in pairs])
    flipped = layout([hamilton.multiply(b, a) for a, b in pairs])
    ordered = layout([hamilton.multiply(a, b) for a, b in pairs])
    raw = api.multiply(api.from_wxyz(p), api.from_wxyz(q))
    converted = api.multiply(api.from_hamilton(p), api.from_hamilton(q))
    np.testing.assert_array_equal(tuple(api.to_wxyz(raw)), flipped)
    np.testing.assert_array_equal(tuple(api.to_hamilton(converted)), ordered)

    # Use a unit input so inversion of the action is easy to spot.
    s = np.sqrt(0.5)
    turn = (s, 0.0, 0.0, s)
    for load, y in ((api.from_wxyz, -1), (api.from_hamilton, 1)):
        result = api.rotate(load(turn), (1, 0, 0))
        np.testing.assert_allclose(tuple(result), (0, y, 0), atol=1e-14)
