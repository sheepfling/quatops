"""Shared integration of nominal and variational equations."""

from collections.abc import Callable

import numpy as np


def rk4(
    y: np.ndarray,
    dt: float,
    rhs: Callable[[float, np.ndarray], np.ndarray],
    *,
    start: float = 0.0,
) -> np.ndarray:
    k1 = rhs(start, y)
    k2 = rhs(start + 0.5 * dt, y + 0.5 * dt * k1)
    k3 = rhs(start + 0.5 * dt, y + 0.5 * dt * k2)
    k4 = rhs(start + dt, y + dt * k3)
    return y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
