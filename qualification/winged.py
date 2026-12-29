"""Unpowered lifting entry, energy management and runway contact on a rotating Earth."""

from dataclasses import dataclass
from math import (
    acos,
    asin,
    atan2,
    cos,
    degrees,
    hypot,
    isclose,
    isfinite,
    pi,
    radians,
    sin,
)

import numpy as np
from scipy.interpolate import PchipInterpolator

from qualification._flight_geometry import cross, east_at, smoothstep, unit
from qualification.orbital import MU, RADIUS, atmosphere, surface_velocity, up_at

__all__ = [
    "APPROACH_M",
    "ENTRY_M",
    "FLARE_M",
    "TERMINAL_M",
    "Airframe",
    "Approach",
    "Glide",
    "Runway",
    "RunwayPoint",
    "Touchdown",
]

ENTRY_M: float = 121920.0
TERMINAL_M: float = 24000.0
APPROACH_M: float = 3048.0
FLARE_M: float = 533.0
_AIR = atmosphere(0.0)
# Effective speed schedule in m/s vs height in meters. Drag can shed excess
# energy. A slow glider cannot use negative drag to regain the schedule.
_SPEED = PchipInterpolator(
    [0, 550, APPROACH_M, 10000, 15000, 20000, TERMINAL_M, 30000],
    [150, 156, 176, 259, 345, 497, 680, 954],
)
_GRADIENT = _SPEED.derivative()


def _bearing(up: np.ndarray, forward: np.ndarray) -> float:
    east = east_at(up)
    return atan2(forward @ east, forward @ cross(up, east))


@dataclass(frozen=True, slots=True, kw_only=True)
class Touchdown:
    """Runway-relative contact. Cross-track and heading errors are positive right."""

    seconds: float
    along_m: float
    cross_m: float
    ground_speed_m_s: float
    sink_m_s: float
    heading_error_deg: float
    on_runway: bool


@dataclass(frozen=True, slots=True, kw_only=True)
class RunwayPoint:
    """Surface distances along the strip and to its right in meters."""

    along_m: float
    cross_m: float


@dataclass(frozen=True, slots=True, kw_only=True)
class Runway:
    """Fixed sea-level strip measured from its approach threshold on the Earth."""

    latitude_deg: float = 28.63
    longitude_deg: float = -80.70
    heading_deg: float = 150.0
    length_m: float = 4572.0
    width_m: float = 91.44

    def __post_init__(self) -> None:
        if not (
            -90 < self.latitude_deg < 90
            and -180 <= self.longitude_deg <= 180
            and 0 <= self.heading_deg < 360
            and 0 < self.width_m < self.length_m < pi * RADIUS
        ):
            raise ValueError("invalid runway location, heading or dimensions")

    def axes(self, seconds: float) -> np.ndarray:
        """Return inertial unit vectors as rows in up, forward, right order at the threshold."""
        start = up_at(self.latitude_deg, self.longitude_deg, seconds)
        east = east_at(start)
        heading = radians(self.heading_deg)
        forward = cos(heading) * cross(start, east) + sin(heading) * east
        return np.stack([start, forward, cross(forward, start)])

    def project(self, position: np.ndarray, seconds: float) -> RunwayPoint:
        """Project an inertial position onto the runway great circle at this epoch."""
        radial, forward, right = self.axes(seconds) @ position
        return RunwayPoint(
            along_m=RADIUS * atan2(forward, radial),
            cross_m=RADIUS * atan2(right, hypot(radial, forward)),
        )

    def contact(
        self, position: np.ndarray, velocity: np.ndarray, seconds: float
    ) -> Touchdown:
        """Measure a sea-level crossing in inertial coordinates against the fixed strip."""
        if not isclose(
            float(np.linalg.norm(position)), RADIUS, rel_tol=0.0, abs_tol=0.01
        ):
            raise ValueError("expected a sea-level contact")
        point = self.project(position, seconds)
        right = self.axes(seconds)[2]
        up = unit(position)
        relative = velocity - surface_velocity(position)
        sink = float(-relative @ up)
        horizontal = relative + sink * up
        # The local forward tangent turns with the runway great circle.
        error = atan2(horizontal @ right, horizontal @ cross(up, right))
        return Touchdown(
            seconds=seconds,
            along_m=point.along_m,
            cross_m=point.cross_m,
            ground_speed_m_s=float(np.linalg.norm(horizontal)),
            sink_m_s=sink,
            heading_error_deg=degrees(error),
            on_runway=0 <= point.along_m <= self.length_m
            and abs(point.cross_m) <= self.width_m / 2,
        )


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Glide:
    """Instantaneous inertial aerodynamic acceleration and commanded flight geometry."""

    acceleration: np.ndarray
    forward: np.ndarray
    lift_axis: np.ndarray
    incidence_rad: float
    bank_rate_rad_s: float


@dataclass(frozen=True, slots=True, kw_only=True)
class Airframe:
    """Effective lifting area, subsonic drag polar and control limits."""

    area_m2: float = 250.0
    parasite_drag: float = 0.046
    induced_drag: float = 0.28
    max_lift: float = 1.3
    max_brake: float = 0.17

    def __post_init__(self) -> None:
        if any(
            not isfinite(x) or x <= 0
            for x in (
                self.area_m2,
                self.parasite_drag,
                self.induced_drag,
                self.max_lift,
            )
        ) or not 0 <= self.max_brake < float("inf"):
            raise ValueError("invalid wing area, drag polar or control limit")


def _glide_angle(height: float) -> float:
    """Steep outer slope followed by a circular pull-up and shallow inner slope."""
    if height > FLARE_M:
        return -radians(
            np.interp(
                height,
                [FLARE_M, APPROACH_M, 6000, 12000, 18000, TERMINAL_M],
                [20, 20, 16, 12, 10, 7],
            )
        )
    if height > 50:
        return -acos(cos(radians(1.5)) - (height - 50) * _CURVATURE)
    return -radians(0.9 + 0.6 * smoothstep(height / 30))


_CURVATURE = (cos(radians(1.5)) - cos(radians(20))) / (FLARE_M - 50)


@dataclass(frozen=True, slots=True, kw_only=True)
class Approach:
    """Speed-controlled bank reversals, heading capture and lift-limited flare.

    Angles are in degrees. The fixed first reversal speed and commanded
    heading belong to the flight plan. They do not follow a moved runway.
    """

    first_reversal_m_s: float = 6237.43
    heading_deg: float = 150.0
    turn_limit_deg: float = 48.0
    roll_limit_deg_s: float = 5.0

    def __post_init__(self) -> None:
        if not (
            3700 <= self.first_reversal_m_s <= 7000
            and 0 <= self.heading_deg < 360
            and 0 < self.turn_limit_deg < 85
            and 0 < self.roll_limit_deg_s < float("inf")
        ):
            raise ValueError("invalid reversal speed, approach heading or bank limits")

    def _reversals(self, speed: float) -> float:
        """Blend three roll reversals without changing the lift magnitude."""
        return (
            -1
            + 2 * smoothstep((speed - 1580) / 370)
            - 2 * smoothstep((speed - 3020) / 450)
            + 2 * smoothstep((speed - self.first_reversal_m_s + 250) / 500)
        )

    def glide(
        self,
        position: np.ndarray,
        velocity: np.ndarray,
        *,
        mass_kg: float,
        bank_rad: float,
        airframe: Airframe,
    ) -> Glide:
        """Resolve lift normal to airspeed and drag against it in inertial axes.

        The high-speed controller regulates sink with bank. As dynamic
        pressure builds, the terminal controller varies lift and speed
        brake. The integrated bank state limits actual roll response.
        """
        radius = float(np.linalg.norm(position))
        up = position / radius
        h = radius - RADIUS
        relative = velocity - surface_velocity(position)
        speed = float(np.linalg.norm(relative))
        forward = unit(relative)
        right = unit(cross(forward, up))
        normal = cross(right, forward)
        vertical = float(up @ velocity)
        g = MU / radius**2
        lift_axis = cos(bank_rad) * normal + sin(bank_rad) * right
        # Synthetic effective coefficient curves against true airspeed, m/s.
        speeds = (0, 500, 900, 1500, 2500, 4500)
        alpha = np.interp(speed, speeds, [10, 13, 17, 23, 33, 40])
        if h > ENTRY_M:
            # The retrograde slew ends above the atmosphere. Orient the body
            # for entry without extrapolating density or applying any force.
            return Glide(
                acceleration=np.zeros(3),
                forward=forward,
                lift_axis=lift_axis,
                incidence_rad=radians(alpha),
                bank_rate_rad_s=0.0,
            )
        q = 0.5 * _AIR.density(h) * speed**2 * airframe.area_m2 / mass_kg
        cd = np.interp(speed, speeds, [0.13, 0.16, 0.22, 0.35, 0.60, 0.85])
        cl = cd * np.interp(speed, speeds, [4.0, 2.6, 2.0, 1.6, 1.25, 1.0])
        sink = np.interp(
            speed,
            [450, 900, 1500, 2500, 4500, 6300, 7450],
            [85, 84, 78, 66, 51, 40, 44],
        )
        # Balance inertial radial acceleration, including path curvature.
        needed = (
            g
            - (velocity @ velocity - vertical**2) / radius
            + q * cd * vertical / speed
            - (sink + vertical) / 28
        )
        vertical_fraction = needed / (q * cl * (normal @ up))
        roll = acos(max(0.16, min(0.875, vertical_fraction)))
        command = roll * smoothstep((100000 - h) / 22000) * self._reversals(speed)
        if h < 30000:
            blend = smoothstep((30000 - h) / (30000 - TERMINAL_M))
            error = radians(self.heading_deg) - _bearing(up, forward)
            turn = atan2(atan2(sin(error), cos(error)) * speed / 8, g)
            limit = radians(self.turn_limit_deg)
            alignment = max(-limit, min(limit, turn)) * smoothstep((18000 - h) / 4000)
            command += blend * (alignment - command)
            # Track flight-path angle in the rotating air frame. The speed
            # brake closes at flare and gear extension adds drag near contact.
            free = (
                -g * up
                - 2 * surface_velocity(relative)
                - surface_velocity(surface_velocity(position))
            )
            gamma = asin(min(1.0, max(-1.0, vertical / speed)))
            bend = _CURVATURE * smoothstep((550 - h) / 34) * smoothstep((h - 44) / 12)
            rate = speed * bend + (_glide_angle(h) - gamma) / 2.5
            lift = (
                speed * rate - speed**2 / radius * cos(gamma) - free @ normal
            ) / cos(bank_rad)
            terminal_cl = min(airframe.max_lift, max(0.06, lift / q))
            polar = (
                airframe.parasite_drag
                + airframe.induced_drag * terminal_cl**2
                + 0.05 * smoothstep((speed - 255) / 90)
                + 0.011 * smoothstep((80 - h) / 40)
            )
            drag = (
                free @ forward
                - float(_GRADIENT(h)) * vertical
                + (speed - float(_SPEED(h))) / 10
            )
            brake = min(airframe.max_brake, max(0.0, drag / q - polar))
            terminal_cd = polar + brake * smoothstep((h - FLARE_M) / 380)
            cd += blend * (terminal_cd - cd)
            cl += blend * (terminal_cl - cl)
            alpha += blend * (terminal_cl / 0.05 - 1 - alpha)

        slew = radians(self.roll_limit_deg_s)
        return Glide(
            acceleration=q * (cl * lift_axis - cd * forward),
            forward=forward,
            lift_axis=lift_axis,
            incidence_rad=radians(alpha),
            bank_rate_rad_s=max(-slew, min(slew, (command - bank_rad) / 2.5)),
        )
