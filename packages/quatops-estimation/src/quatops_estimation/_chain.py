"""Shared free-chain kernels in derivative block order."""

from math import factorial

import numpy as np


def free_flow(order: int, dt: float) -> np.ndarray:
    flow = np.eye(order)
    for k in range(1, order):
        flow += np.eye(order, k=k) * (dt**k / factorial(k))
    return flow


def continuous_noise(order: int, dt: float, axes: np.ndarray) -> np.ndarray:
    # Integrate products of the final column of exp(F t) exactly.
    powers = range(order - 1, -1, -1)
    kernel = [
        [
            dt ** (i + j + 1) / (factorial(i) * factorial(j) * (i + j + 1))
            for j in powers
        ]
        for i in powers
    ]
    return np.kron(kernel, axes)
