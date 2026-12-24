"""Exact 3D derivative-chain transitions in world coordinates."""

from dataclasses import dataclass
from math import isfinite
from typing import Literal, get_args

import numpy as np

from ._chain import continuous_noise, free_flow
from ._filter import covariance

__all__ = ["Layout", "Transition", "transition"]

type Layout = Literal["P", "PV", "PVA", "PVAJ"]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Transition:
    """State transition and independent discrete covariance in derivative order."""

    phi: np.ndarray
    noise: np.ndarray


def _axes(value: float | np.ndarray) -> np.ndarray:
    if isinstance(value, np.ndarray):
        return covariance(value, 3)
    if not isfinite(value) or value < 0:
        raise ValueError("expected a finite nonnegative variance or density")
    return value * np.eye(3)


def transition(
    layout: Layout,
    dt: float,
    *,
    spectral_density: float | np.ndarray = 0.0,
    start_increment: float | np.ndarray | None = None,
    held_acceleration: float | np.ndarray | None = None,
) -> Transition:
    """Sample a free derivative chain over dt seconds, including zero.

    Each letter adds a three-axis block in SI units. White noise drives
    the derivative of the last block. Supply its spectral density and/or
    independent discrete covariances as isotropic scalars or 3×3 matrices.
    start_increment adds one event to the last block before flow, even
    at zero duration. held_acceleration draws once per PV interval.
    Omit all three for deterministic flow. Results are caller-owned.
    """
    if layout not in get_args(Layout.__value__):
        raise ValueError("unknown derivative chain")
    if not isfinite(dt) or dt < 0:
        raise ValueError("dt must be finite and nonnegative")
    order = len(layout)
    flow = free_flow(order, dt)
    noise = continuous_noise(order, dt, _axes(spectral_density))
    if start_increment is not None:
        impulse = flow[:, -1]
        noise += np.kron(np.outer(impulse, impulse), _axes(start_increment))
    if held_acceleration is not None:
        if layout != "PV":
            raise ValueError("held acceleration requires PV")
        held = [dt**2 / 2, dt]
        noise += np.kron(np.outer(held, held), _axes(held_acceleration))
    return Transition(phi=np.kron(flow, np.eye(3)), noise=noise)
