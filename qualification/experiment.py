"""Sample independent vehicle trajectories and replay sensor-only estimator inputs."""

from collections.abc import Callable, Iterator
from dataclasses import dataclass
from math import isclose, isfinite

import numpy as np
from imu_error_model import ImuModel, load_example_profile
from numpy.random import SeedSequence, default_rng
from scipy.spatial.transform import Rotation

from qualification._imu_scale import OutputScale
from qualification.trajectory import Trajectory
from quatops.python import hamilton

__all__ = [
    "Experiment",
    "Fix",
    "Inputs",
    "Observation",
    "Receiver",
    "Result",
    "Sample",
    "Sensors",
]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Sample[P]:
    """Interval-mean body readings and independent inertial truth at interval end."""

    phase: P
    seconds: float
    dt: float
    gyro: np.ndarray
    force: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    attitude: Rotation
    acceleration: np.ndarray
    phase_seconds: float
    bias: np.ndarray | None = None
    body_rate: np.ndarray | None = None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Fix:
    """Antenna position and navigation-origin velocity in world axes."""

    position: np.ndarray
    velocity: np.ndarray


@dataclass(frozen=True, slots=True, kw_only=True)
class Sensors:
    """Instrument profile, sampling rate and independent fix periods and noise in SI.

    A period of None disables that receiver. Angles are in radians.
    lever_arm is the GPS position antenna offset in body meters. The
    independent world velocity fix still measures the navigation origin.
    """

    profile: str = "hg1700ag58"
    hz: int = 10
    fix_period_s: float | None = 1.0
    star_period_s: float | None = 2.0
    position_std: float = 3.0
    velocity_std: float = 0.15
    star_std: float = 0.005
    lever_arm: hamilton.Vector = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        if not isinstance(self.hz, int) or self.hz < 2:
            raise ValueError("expected at least 2 Hz")
        for period in (self.fix_period_s, self.star_period_s):
            if period is not None and (not isfinite(period) or period < 1 / self.hz):
                raise ValueError("fix period must span at least one sensor interval")
        for std in (self.position_std, self.velocity_std, self.star_std):
            if not isfinite(std) or std < 0:
                raise ValueError("sensor deviations must be finite and nonnegative")
        if len(self.lever_arm) != 3 or not all(map(isfinite, self.lever_arm)):
            raise ValueError("expected a finite three-component GPS lever arm")
        object.__setattr__(self, "lever_arm", tuple(self.lever_arm))


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Inputs:
    """Measurements visible to the filter, without phase, truth or simulated bias."""

    seconds: float
    dt: float
    gyro: np.ndarray
    force: np.ndarray
    fix: Fix | None
    star: hamilton.Quaternion | None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Observation[P]:
    """One sensor realization with a separate reference for scoring."""

    reference: Sample[P]
    inputs: Inputs


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Result[P, S](Observation[P]):
    """An estimate paired with its measurements and reference for scoring."""

    estimate: S


class Receiver[P]:
    """Draw fixes at the first requested epoch reaching each deadline.

    Consume draws before masking so a blackout never changes subsequent noise.
    The second argument to withheld selects tracker (True) or GPS (False).
    """

    def __init__(
        self,
        sensors: Sensors,
        *,
        seed: int,
        withheld: Callable[[Sample[P], bool], bool] | None = None,
    ) -> None:
        self._sensors = sensors
        self._withheld = withheld
        self._fix = default_rng(SeedSequence(seed, spawn_key=(2,)))
        self._star = default_rng(SeedSequence(seed, spawn_key=(3,)))
        self._fix_index = 1
        self._star_index = 1

    def fix(self, sample: Sample[P]) -> Fix | None:
        """Return the scheduled world-frame position and velocity when available."""
        cfg = self._sensors
        if (
            cfg.fix_period_s is None
            or sample.seconds + 1e-12 < self._fix_index * cfg.fix_period_s
        ):
            return None
        self._fix_index += 1
        position = sample.position + self._fix.normal(0.0, cfg.position_std, 3)
        if any(cfg.lever_arm):
            position += sample.attitude.apply(cfg.lever_arm)
        velocity = sample.velocity + self._fix.normal(0.0, cfg.velocity_std, 3)
        if self._withheld and self._withheld(sample, False):
            return None
        return Fix(position=position, velocity=velocity)

    def star(self, sample: Sample[P]) -> hamilton.Quaternion | None:
        """Return a scheduled Hamilton body-to-world fix when available."""
        cfg = self._sensors
        if (
            cfg.star_period_s is None
            or sample.seconds + 1e-12 < self._star_index * cfg.star_period_s
        ):
            return None
        self._star_index += 1
        reading = sample.attitude * Rotation.from_rotvec(
            self._star.normal(0.0, cfg.star_std, 3)
        )
        if self._withheld and self._withheld(sample, True):
            return None
        return hamilton.from_xyzw(reading.as_quat())


@dataclass(frozen=True, slots=True, kw_only=True)
class Experiment[P]:
    """Compose a truth generator taking only sample Hz with an instrument suite.

    Truth begins at zero elapsed time and zero cumulative specific impulse.
    """

    trajectory: Trajectory[P]
    sensors: Sensors
    withheld: Callable[[Sample[P], bool], bool] | None = None

    def samples(self, *, seed: int, capture_bias: bool = False) -> Iterator[Sample[P]]:
        """Generate paired inertial observations and scoring references."""
        cfg = load_example_profile(self.sensors.profile).config
        scale = OutputScale.from_config(cfg)
        sensor = ImuModel(cfg, rng=default_rng(SeedSequence(seed, spawn_key=(0,))))
        impulse = np.zeros(3)
        sensor.measure(0.0, impulse, self.trajectory.initial_attitude.as_matrix())
        previous = 0.0
        for truth in self.trajectory(self.sensors.hz):
            if not (
                0 < truth.dt <= 1 / self.sensors.hz + 1e-9
                and isclose(truth.seconds - previous, truth.dt, abs_tol=1e-9)
            ):
                raise ValueError(
                    "trajectory timestamps must agree with sensor intervals"
                )
            previous = truth.seconds
            reading = sensor.measure(
                truth.seconds, truth.impulse, truth.attitude.as_matrix()
            )
            bias = None
            if capture_bias:
                snapshot = sensor.snapshot()
                bias = np.concatenate(
                    [
                        np.add(
                            snapshot.accelerometer_turn_on_bias,
                            snapshot.accelerometer_bias,
                        ),
                        np.add(
                            snapshot.gyroscope_turn_on_bias, snapshot.gyroscope_bias
                        ),
                    ]
                )
                for component in snapshot.accelerometer_flicker_states:
                    bias[:3] += component
                for component in snapshot.gyroscope_flicker_states:
                    bias[3:] += component
            yield Sample(
                bias=bias,
                phase=truth.phase,
                seconds=truth.seconds,
                phase_seconds=truth.phase_seconds,
                dt=truth.dt,
                gyro=reading.angular_rate / scale.gyro,
                force=reading.acceleration / scale.accel,
                position=truth.position,
                velocity=truth.velocity,
                attitude=truth.attitude,
                acceleration=truth.acceleration,
                body_rate=truth.body_rate,
            )

    def observations(self, *, seed: int) -> Iterator[Observation[P]]:
        """Sample the IMU and both receivers once for replay by one or more filters."""
        receiver = Receiver(self.sensors, seed=seed, withheld=self.withheld)
        for sample in self.samples(seed=seed):
            inputs = Inputs(
                seconds=sample.seconds,
                dt=sample.dt,
                gyro=sample.gyro,
                force=sample.force,
                fix=receiver.fix(sample),
                star=receiver.star(sample),
            )
            yield Observation(reference=sample, inputs=inputs)

    def run[S](
        self, *, seed: int, initial: S, step: Callable[[S, Inputs], S]
    ) -> Iterator[Result[P, S]]:
        """Advance a filter on measurements alone and stream scored endpoints."""
        state = initial
        for row in self.observations(seed=seed):
            state = step(state, row.inputs)
            yield Result(reference=row.reference, inputs=row.inputs, estimate=state)
