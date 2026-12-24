"""Additive-noise moment transforms in a local error chart."""

from dataclasses import dataclass
from math import isfinite, pi, sqrt
from typing import Literal

import numpy as np

from quatops.python import hamilton

type Algorithm = Literal["ekf", "ckf", "ukf"]


def qr_root(columns: np.ndarray) -> np.ndarray:
    """Lower triangular factor of columns @ columns.T, including rank loss."""
    r = np.linalg.qr(columns.T, mode="r")
    return r.T * np.where(np.diag(r) < 0, -1.0, 1.0)


def root(p: np.ndarray) -> np.ndarray:
    try:
        return np.linalg.cholesky(p)
    except np.linalg.LinAlgError:
        values, basis = np.linalg.eigh(p)
        if values[0] < -64 * np.finfo(float).eps * np.max(np.abs(p)):
            raise ValueError("indefinite covariance") from None
        return qr_root(basis * np.sqrt(np.maximum(0, values)))


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Points:
    offsets: np.ndarray
    mean_weights: np.ndarray
    scales: np.ndarray

    def columns(self, values: np.ndarray, mean: np.ndarray) -> np.ndarray:
        return (values - mean).T * self.scales


def points(factor: np.ndarray, *, unscented: bool) -> Points:
    dimension, n = factor.shape
    # UKF alpha=1, beta=2, kappa=1 keeps all covariance weights positive.
    radius = n + int(unscented)
    offsets = np.zeros((2 * n + int(unscented), dimension))
    offsets[:n] = sqrt(radius) * factor.T
    offsets[n : 2 * n] = -offsets[:n]
    weights = np.full(len(offsets), 0.5 / radius)
    scales = np.sqrt(weights)
    if unscented:
        weights[-1] = 1.0 / radius
        scales[-1] = sqrt(weights[-1] + 2.0)
    return Points(offsets=offsets, mean_weights=weights, scales=scales)


def validated_factor(factor: np.ndarray, size: int) -> np.ndarray:
    s = np.asarray(factor)
    if (
        s.shape != (size, size)
        or s.dtype.kind not in "iuf"
        or not np.isfinite(s).all()
        or np.any(np.triu(s, 1))
    ):
        raise ValueError("expected a finite lower triangular error factor")
    s = s.astype(float, copy=True)
    s.flags.writeable = False
    return s


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class RootCorrection:
    delta: np.ndarray
    columns: np.ndarray


def condition(
    x: np.ndarray,
    y: np.ndarray,
    residual: np.ndarray,
    std: float,
    max_nis: float | None,
    *,
    angle: slice,
) -> RootCorrection | None:
    if not isfinite(std) or std <= 0:
        raise ValueError("expected positive finite std")
    return condition_noise(
        x, y, residual, std * np.eye(3), max_nis, angle=angle
    ).correction


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Conditioning:
    correction: RootCorrection | None
    innovation_factor: np.ndarray
    nis: float


def condition_noise(
    x: np.ndarray,
    y: np.ndarray,
    residual: np.ndarray,
    noise_factor: np.ndarray,
    max_nis: float | None,
    *,
    angle: slice | None = None,
) -> Conditioning:
    if max_nis is not None and (not isfinite(max_nis) or max_nis < 0):
        raise ValueError("expected a nonnegative finite gate")
    # Block QR yields innovation, gain times innovation root, and conditional
    # factor together. No covariance subtraction or rank downdate is needed.
    m = len(residual)
    joint = qr_root(np.block([[y, noise_factor], [x, np.zeros((len(x), m))]]))
    factor = joint[:m, :m]
    white = np.linalg.solve(factor, residual)
    nis = float(white @ white)
    correction = None
    if isfinite(nis) and (max_nis is None or nis <= max_nis):
        delta = joint[m:, :m] @ white
        posterior = joint[m:, m:]
        if angle is not None:
            posterior[angle] = (
                np.asarray(hamilton.so3_right_jacobian(delta[angle])) @ posterior[angle]
            )
        correction = RootCorrection(delta=delta, columns=posterior)
    return Conditioning(correction=correction, innovation_factor=factor, nis=nis)


def attitude_mean(
    attitudes: list[hamilton.Quaternion], weights: np.ndarray, q: hamilton.Quaternion
) -> hamilton.Quaternion:
    for _ in range(24):
        offsets = np.array([hamilton.boxminus(a, q, frame="body") for a in attitudes])
        if np.any(np.linalg.norm(offsets, axis=1) >= pi - 1e-10):
            raise ValueError("ambiguous rotation mean at the cut locus")
        shift = weights @ offsets
        if np.linalg.norm(shift) < 1e-12:
            return q
        q = hamilton.boxplus(q, shift, frame="body")
    raise ValueError("rotation mean failed to converge")


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Split:
    cloud: Points
    linear: np.ndarray
    invariant: np.ndarray


def split(
    factor: np.ndarray, nonlinear: tuple[int, ...], linear: tuple[int, ...] = ()
) -> Split:
    """Davis conditional lift. Reorder rows before triangularizing, then undo row order."""
    n = len(factor)
    active = nonlinear + linear
    if (
        not active
        or any(type(i) is not int or not 0 <= i < n for i in active)
        or len(set(active)) != len(active)
    ):
        raise ValueError("expected distinct in-range axes and at least one active axis")
    if active != tuple(range(len(active))):
        order = [*active, *(i for i in range(n) if i not in active)]
        factor = qr_root(factor[order])[np.argsort(order)]
    q = len(nonlinear)
    return Split(
        cloud=points(factor[:, :q], unscented=False)
        if q
        else Points(
            offsets=np.zeros((1, n)), mean_weights=np.ones(1), scales=np.ones(1)
        ),
        linear=factor[:, q : len(active)],
        invariant=factor[:, len(active) :],
    )
