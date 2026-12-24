"""Six-error attitude MEKF using Solà's local angular error (2017, §§5–6).

Hamilton wxyz maps body to world. The true attitude is q ⊗ Exp(δθ).
Covariance coordinates are [δθ_body (rad), δb_gyro (rad/s)].
"""

from __future__ import annotations

from dataclasses import dataclass
from math import degrees, isfinite
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike

from quatops.python import hamilton

__all__ = ["Propagation", "State", "observe_attitude", "observe_vector", "predict"]


Propagation = Literal["sola", "van_loan"]


def _vector(value: ArrayLike) -> np.ndarray:
    array = np.asarray(value)
    if (
        array.shape != (3,)
        or array.dtype.kind not in "iuf"
        or not np.isfinite(array).all()
    ):
        raise ValueError("expected three finite real components")
    return array.astype(float, copy=False)


@dataclass(frozen=True, eq=False)
class State:
    """Estimate after injection, with zero error mean.

    Construction normalizes the attitude and snapshots the symmetric 6×6
    covariance. The covariance is read-only. Compare estimates numerically because
    array equality returns an array of booleans.
    """

    attitude: hamilton.Quaternion
    bias: hamilton.Vector
    covariance: np.ndarray

    def __post_init__(self) -> None:
        x, y, z = _vector(self.bias)
        p = np.asarray(self.covariance)
        if p.shape != (6, 6) or p.dtype.kind not in "iuf" or not np.isfinite(p).all():
            raise ValueError("expected a finite real 6x6 covariance")
        p = p.astype(float, copy=False)
        tolerance = 64 * np.finfo(float).eps * np.max(np.abs(p))
        if np.max(np.abs(p - p.T)) > tolerance:
            raise ValueError("covariance must be symmetric")
        p = 0.5 * p + 0.5 * p.T
        if np.linalg.eigvalsh(p)[0] < -tolerance:
            raise ValueError("covariance must be positive semidefinite")
        p.flags.writeable = False
        object.__setattr__(self, "attitude", hamilton.normalize(self.attitude))
        object.__setattr__(self, "bias", (float(x), float(y), float(z)))
        object.__setattr__(self, "covariance", p)


def predict(
    state: State,
    gyro: ArrayLike,
    *,
    dt: float,
    gyro_std: float,
    bias_walk_std: float,
    method: Propagation = "sola",
) -> State:
    """Propagate one held body rate in rad/s over positive dt in seconds.

    Supply per-sample gyro standard deviation (rad/s) and bias random walk
    ((rad/s)/sqrt(s)). Both are isotropic and independent.
    Only covariance propagation changes with method. The default uses Solà's
    short-step model. Van Loan integrates the frozen linearized model with SciPy.
    """
    if not isfinite(dt) or dt <= 0:
        raise ValueError("dt must be finite and positive")
    if not all(isfinite(s) and s >= 0 for s in (gyro_std, bias_walk_std)):
        raise ValueError("noise strengths must be finite and nonnegative")
    rate = _vector(gyro) - state.bias
    step = hamilton.from_rotvec(rate * dt)
    if method == "sola":
        # Solà (260c,e), (261c,e), (263), (265), (269). The bias block
        # uses the paper's first-order approximation for short IMU intervals.
        f = np.eye(6)
        f[:3, :3] = np.asarray(hamilton.to_rotation_matrix(step)).T
        f[:3, 3:] = -dt * np.eye(3)
        p = f @ state.covariance @ f.T
        p[:3, :3] += (gyro_std * dt) ** 2 * np.eye(3)
        p[3:, 3:] += bias_walk_std**2 * dt * np.eye(3)
    elif method == "van_loan":
        p = _van_loan(
            state.covariance,
            rate,
            dt=dt,
            gyro_std=gyro_std,
            bias_walk_std=bias_walk_std,
        )
    else:
        raise ValueError(f"unknown propagation method: {method!r}")
    return State(
        attitude=hamilton.multiply(state.attitude, step), bias=state.bias, covariance=p
    )


def _van_loan(
    prior: np.ndarray,
    rate: np.ndarray,
    *,
    dt: float,
    gyro_std: float,
    bias_walk_std: float,
) -> np.ndarray:
    """Integrate local angle and bias covariance at a constant corrected rate."""
    from scipy.linalg import expm  # noqa: PLC0415 - keep the default demo NumPy-only

    f = np.zeros((6, 6))
    f[:3, :3] = -np.asarray(hamilton.skew_matrix(rate))
    f[:3, 3:] = -np.eye(3)
    # Convert per-sample rate variance to continuous intensity. Bias walk
    # is already specified per sqrt(second). The noise sources are independent.
    q = np.diag([gyro_std**2 * dt] * 3 + [bias_walk_std**2] * 3)
    block = expm(dt * np.block([[f, q], [np.zeros_like(f), -f.T]]))
    phi = block[:6, :6]
    return phi @ prior @ phi.T + block[:6, 6:] @ phi.T


def _correct(
    state: State, residual: np.ndarray, jacobian: np.ndarray, std: float
) -> State:
    if not isfinite(std) or std <= 0:
        raise ValueError("observation standard deviation must be finite and positive")
    p = state.covariance
    noise = std**2 * np.eye(3)
    cross = p @ jacobian.T
    gain = np.linalg.solve(jacobian @ cross + noise, cross.T).T
    delta = gain @ residual
    # Joseph form (Solà §6.1), then transport all blocks to the new tangent.
    a = np.eye(6) - gain @ jacobian
    posterior = a @ p @ a.T + gain @ noise @ gain.T
    reset = np.eye(6)
    reset[:3, :3] = hamilton.so3_right_jacobian(delta[:3])
    x, y, z = state.bias + delta[3:]
    return State(
        attitude=hamilton.boxplus(state.attitude, delta[:3], frame="body"),
        bias=(float(x), float(y), float(z)),
        covariance=reset @ posterior @ reset.T,
    )


def observe_vector(
    state: State, *, world: ArrayLike, body: ArrayLike, std: float
) -> State:
    """Fuse a body measurement of a known nonzero world vector.

    Use the same physical units for both vectors and the per-axis measurement
    standard deviation. Magnitudes are retained. One direction leaves rotation
    about that direction unobservable.
    """
    reference = _vector(world)
    if not reference.any():
        raise ValueError("world reference must be nonzero")
    expected = hamilton.rotate(hamilton.conjugate(state.attitude), reference)
    # Exp(-δθ) v ≈ v + [v]× δθ for a body-frame observation.
    h = np.zeros((3, 6))
    h[:, :3] = hamilton.skew_matrix(expected)
    return _correct(state, _vector(body) - expected, h, std)


def observe_attitude(
    state: State, measured: hamilton.Quaternion, *, std: float
) -> State:
    """Fuse an independent body-to-world attitude with local per-axis std in radians."""
    residual = hamilton.boxminus(measured, state.attitude, frame="body")
    return _correct(state, np.asarray(residual), np.eye(3, 6), std)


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
