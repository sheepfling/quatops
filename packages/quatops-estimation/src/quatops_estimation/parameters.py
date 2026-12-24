"""Scalar dynamics for named navigation parameters."""

from collections.abc import Callable
from dataclasses import dataclass
from math import exp, expm1, isfinite, log

__all__ = ["ParameterModel", "ParameterStep", "PiecewiseOU"]


@dataclass(frozen=True, slots=True, kw_only=True)
class ParameterStep:
    """Predicted value, derivative with respect to the input and additive variance."""

    value: float
    derivative: float
    variance: float

    def __post_init__(self) -> None:
        """Reject invalid scalar flows before they reach the navigation covariance."""
        if (
            not isfinite(self.value)
            or not isfinite(self.derivative)
            or not isfinite(self.variance)
            or self.variance < 0
        ):
            raise ValueError("expected finite parameter step and nonnegative variance")


type ParameterModel = Callable[[float, float], ParameterStep]


@dataclass(frozen=True, slots=True, kw_only=True)
class PiecewiseOU:
    """Mean-reverting scalar with a closed interval of weak or zero drift.

    Supply an interior equilibrium, rates in inverse seconds and a common
    diffusion spectral density in squared parameter units per second.
    Bounds select rates. They do not clip estimates or guarantee positivity.
    Set interior_rate to zero for free diffusion inside the interval.
    """

    lower: float
    upper: float
    equilibrium: float
    lower_rate: float
    upper_rate: float
    interior_rate: float = 0.0
    spectral_density: float = 0.0

    def __post_init__(self) -> None:
        """Require finite bounds, nonnegative diffusion and stronger exterior rates."""
        if not all(
            isfinite(v)
            for v in (
                self.lower,
                self.upper,
                self.equilibrium,
                self.lower_rate,
                self.upper_rate,
                self.interior_rate,
                self.spectral_density,
            )
        ):
            raise ValueError("expected finite OU parameters")
        if not self.lower < self.equilibrium < self.upper:
            raise ValueError("equilibrium must lie strictly inside the interval")
        if not 0 <= self.interior_rate < min(self.lower_rate, self.upper_rate):
            raise ValueError("exterior rates must exceed the nonnegative interior rate")
        if self.spectral_density < 0:
            raise ValueError("expected nonnegative spectral density")

    def _variance(self, rate: float, dt: float) -> float:
        return self.spectral_density * (
            dt if rate == 0 else -expm1(-2 * rate * dt) / (2 * rate)
        )

    def __call__(self, value: float, dt: float) -> ParameterStep:
        """Split at a deterministic crossing and freeze its time for diffusion.

        The derivative includes the dependence of crossing time on the input.
        At an exact endpoint crossing use the incoming derivative. Noise uses
        the nominal rate schedule, an approximation near either boundary.
        """
        if not isfinite(value) or not isfinite(dt) or dt < 0:
            raise ValueError("expected finite value and finite nonnegative dt")
        rate = self.interior_rate
        if value < self.lower or value > self.upper:
            below = value < self.lower
            bound = self.lower if below else self.upper
            rate = self.lower_rate if below else self.upper_rate
            crossing = (
                log((value - self.equilibrium) / (bound - self.equilibrium)) / rate
            )
            if crossing < dt:
                remaining = dt - crossing
                phi = exp(-self.interior_rate * remaining)
                return ParameterStep(
                    value=bound
                    + (self.equilibrium - bound)
                    * (-expm1(-self.interior_rate * remaining)),
                    derivative=phi
                    * (self.interior_rate / rate)
                    * exp(-rate * crossing),
                    variance=phi**2 * self._variance(rate, crossing)
                    + self._variance(self.interior_rate, remaining),
                )
        return ParameterStep(
            value=value + (self.equilibrium - value) * (-expm1(-rate * dt)),
            derivative=exp(-rate * dt),
            variance=self._variance(rate, dt),
        )
