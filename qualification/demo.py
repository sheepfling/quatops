"""Estimate attitude and gyro bias on a stationary platform."""

from math import degrees

import numpy as np

from quatops.python import hamilton
from quatops_estimation.mekf import State, observe_vector, predict


def _demo() -> None:
    # Level, stationary platform. Two nonparallel references constrain heading.
    initial = State(
        attitude=hamilton.from_rotvec((0.08, -0.05, 0.12)),
        bias=(0.0, 0.0, 0.0),
        covariance=np.diag([0.2**2] * 3 + [0.05**2] * 3),
    )
    bias = (0.01, -0.02, 0.015)
    state = initial
    for i in range(500):
        state = predict(state, bias, dt=0.01, gyro_std=0.002, bias_walk_std=0.0001)
        if (i + 1) % 10 == 0:
            for axis in ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0)):
                state = observe_vector(state, world=axis, body=axis, std=0.01)
    for label, estimate in {"initial": initial, "after 5 s": state}.items():
        angle = hamilton.rotation_distance(estimate.attitude, (1, 0, 0, 0))
        print(
            f"{label}: attitude error {degrees(angle):.5f} deg, bias {estimate.bias} rad/s"
        )
    print(f"simulated gyro bias: {bias} rad/s")


if __name__ == "__main__":
    _demo()
