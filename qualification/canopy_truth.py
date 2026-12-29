"""Reproducible synthetic canopy disturbances for powered flight truth."""

from dataclasses import asdict, dataclass
from json import dumps, loads
from math import cos, exp, isfinite, sin, tau
from random import Random

__all__ = ["CanopyProfile", "Gust", "HorizontalWind"]


@dataclass(frozen=True, slots=True, kw_only=True)
class HorizontalWind:
    """Local air velocity relative to the rotating atmosphere, in m/s."""

    east: float
    north: float


@dataclass(frozen=True, slots=True, kw_only=True)
class Gust:
    """One horizontal sinusoid, directed from east toward north in radians."""

    direction_rad: float
    amplitude_m_s: float
    frequency_hz: float
    phase_rad: float

    def __post_init__(self) -> None:
        values = (
            self.direction_rad,
            self.amplitude_m_s,
            self.frequency_hz,
            self.phase_rad,
        )
        if (
            not all(map(isfinite, values))
            or self.amplitude_m_s < 0
            or self.frequency_hz <= 0
        ):
            raise ValueError(
                "expected finite gust with nonnegative amplitude and positive frequency"
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class CanopyProfile:
    """Wind and swing parameters in local east/north axes, before deployment ramp."""

    seed: int
    direction_rad: float
    speed_m_s: float
    gusts: tuple[Gust, ...]
    swing_hz: float
    swing_fraction: float
    decay_per_s: float
    swing_phase_rad: float

    def __post_init__(self) -> None:
        values = (
            self.direction_rad,
            self.speed_m_s,
            self.swing_hz,
            self.swing_fraction,
            self.decay_per_s,
            self.swing_phase_rad,
        )
        if (
            not all(map(isfinite, values))
            or min(self.speed_m_s, self.swing_fraction, self.decay_per_s) < 0
            or self.swing_hz <= 0
        ):
            raise ValueError(
                "expected finite canopy parameters, positive frequency and nonnegative speed, amplitude and damping"
            )

    @staticmethod
    def draw(seed: int) -> "CanopyProfile":
        """Sample once per block, independently of the sensor and solver clocks."""
        rng = Random(seed)

        def gust(*, low: float, high: float, scale: float) -> Gust:
            return Gust(
                direction_rad=rng.uniform(0, tau),
                amplitude_m_s=rng.uniform(0.5, 1.5) * scale,
                frequency_hz=rng.uniform(low, high),
                phase_rad=rng.uniform(0, tau),
            )

        return CanopyProfile(
            seed=seed,
            direction_rad=rng.uniform(0, tau),
            speed_m_s=rng.uniform(3, 7),
            gusts=(
                gust(low=0.015, high=0.05, scale=1.0),
                gust(low=0.05, high=0.12, scale=0.4),
                gust(low=0.12, high=0.3, scale=0.15),
            ),
            swing_hz=rng.uniform(0.12, 0.25),
            swing_fraction=rng.uniform(0.035, 0.09),
            decay_per_s=rng.uniform(0.001, 0.006),
            swing_phase_rad=rng.uniform(0, tau),
        )

    def wind(self, seconds: float) -> HorizontalWind:
        """Evaluate the mean flow and gust spectrum at canopy age in seconds."""
        east = self.speed_m_s * cos(self.direction_rad)
        north = self.speed_m_s * sin(self.direction_rad)
        for g in self.gusts:
            speed = g.amplitude_m_s * sin(tau * g.frequency_hz * seconds + g.phase_rad)
            east += speed * cos(g.direction_rad)
            north += speed * sin(g.direction_rad)
        return HorizontalWind(east=east, north=north)

    def swing(self, seconds: float) -> float:
        """Return signed transverse load divided by drag before area scaling."""
        return (
            self.swing_fraction
            * exp(-self.decay_per_s * seconds)
            * sin(tau * self.swing_hz * seconds + self.swing_phase_rad)
        )

    def to_json(self) -> str:
        """Record all draws for trace comparison and independent reproduction."""
        return dumps(asdict(self), sort_keys=True, allow_nan=False)

    @staticmethod
    def from_json(data: str) -> "CanopyProfile":
        """Restore the saved waveform even if the sampling ranges change."""
        values = loads(data)
        values["gusts"] = tuple(Gust(**g) for g in values["gusts"])
        return CanopyProfile(**values)
