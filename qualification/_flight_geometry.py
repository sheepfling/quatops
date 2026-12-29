"""Geometry shared by the capsule and lifting-body truth models."""

import numpy as np

from quatops.python import hamilton


def unit(v: np.ndarray) -> np.ndarray:
    norm = float(np.linalg.norm(v))
    if norm < 1e-12:
        raise ArithmeticError("degenerate flight guidance axis")
    return v / norm


def cross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.asarray(hamilton.skew_matrix(a)) @ b


def smoothstep(u: float) -> float:
    u = min(1.0, max(0.0, u))
    return u * u * (3 - 2 * u)


def east_at(up: np.ndarray) -> np.ndarray:
    east = np.array([-up[1], up[0], 0.0])
    return unit(east) if np.linalg.norm(east) > 1e-12 else np.array([0.0, 1.0, 0.0])
