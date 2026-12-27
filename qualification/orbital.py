"""Shared spherical Earth environment for inertial qualification flights in SI."""

from dataclasses import replace
from math import cos, radians, sin

import numpy as np

from quatops_estimation.aerodynamics import (
    Aerodynamics,
    DensityLevel,
    LayeredAtmosphere,
)

__all__ = ["MU", "RADIUS", "SPIN", "atmosphere", "gravity", "surface_velocity", "up_at"]

MU: float = 3.986004418e14
RADIUS: float = 6378137.0
SPIN: float = 7.292115e-5


def gravity(position: np.ndarray) -> np.ndarray:
    """Return central gravity in m/s² at a geocentric inertial position in meters."""
    return -MU * position / np.linalg.norm(position) ** 3


def surface_velocity(position: np.ndarray) -> np.ndarray:
    """Return the inertial velocity of co-rotating air in m/s."""
    return SPIN * np.array([-position[1], position[0], 0.0])


def up_at(latitude_deg: float, longitude_deg: float, seconds: float) -> np.ndarray:
    """Return the inertial zenith at a rotating site, with east-positive longitude."""
    lat = radians(latitude_deg)
    lon = radians(longitude_deg) + SPIN * seconds
    return np.array([cos(lat) * cos(lon), cos(lat) * sin(lon), sin(lat)])


def atmosphere(coefficient: float) -> LayeredAtmosphere:
    """Build a rotating standard atmosphere with a scalar drag coefficient in m²/kg."""
    air = Aerodynamics.csac(coefficient=coefficient, density=1.225)
    shell = LayeredAtmosphere.standard(
        air=air, radius=RADIUS, angular_velocity=(0.0, 0.0, SPIN)
    )
    # Allow near-surface estimation errors and solver stages past the ground event.
    return replace(
        shell, levels=(DensityLevel(altitude=-1000.0, density=1.225), *shell.levels)
    )
