"""Optional JSON configuration for a navigation IMM and its sensors."""

from dataclasses import dataclass
from functools import partial
from math import isfinite, sqrt
from typing import Annotated, Literal, Self

import numpy as np
from pydantic import Field, model_validator

from quatops.python import hamilton

from ._config import Config
from .eskf import MotionModel, State
from .filtering import MotionAlgorithm
from .forces import CentralGravity, TranslationalDynamics
from .imm import Bank, GyroControl, Mode
from .measurements import GpsPosition, StarTracker, WorldVelocity
from .motion import FreeChain, KinematicBicycle, QuadraticDrag
from .process_noise import Driver, WhiteNoise
from .switching_config import Schedule, SwitchingConfig

__all__ = [
    "Bicycle",
    "Coast",
    "Drag",
    "Gravity",
    "ModeConfig",
    "Motion",
    "NavigationConfig",
    "NavigationSetup",
    "SensorConfig",
]


class Bicycle(Config, frozen=True):
    """A road motion document using the native rear-axle model directly."""

    kind: Annotated[
        Literal["bicycle"], Field(description="Select planar no-slip rolling motion.")
    ]
    controls: Annotated[
        KinematicBicycle,
        Field(
            description="Wheelbase in m, signed speed in m/s, left steering in radians and independent control deviations."
        ),
    ]


class Coast(Config, frozen=True):
    """Free motion in world coordinates."""

    kind: Annotated[
        Literal["coast"],
        Field(description="Retain velocity or the estimated acceleration."),
    ]


class Drag(Config, frozen=True):
    """Prescribed quadratic drag in a constant world wind."""

    kind: Annotated[
        Literal["drag"], Field(description="Select quadratic air resistance.")
    ]
    coefficient: Annotated[
        float,
        Field(ge=0, description="Drag factor including density, in inverse meters."),
    ]
    wind: Annotated[
        hamilton.Vector, Field(description="World air velocity in m/s.")
    ] = (0.0, 0.0, 0.0)
    external_acceleration: Annotated[
        hamilton.Vector,
        Field(description="Non-drag world acceleration including gravity, in m/s²."),
    ] = (0.0, 0.0, 0.0)


class Gravity(Config, frozen=True):
    """Inertial point-mass gravity."""

    kind: Annotated[Literal["gravity"], Field(description="Select central gravity.")]
    mu: Annotated[float, Field(gt=0, description="Gravitational parameter in m³/s².")]
    substeps: Annotated[
        int, Field(gt=0, description="RK4 intervals per prediction.")
    ] = 1


type Motion = Annotated[Bicycle | Coast | Drag | Gravity, Field(discriminator="kind")]


class ModeConfig(Config, frozen=True):
    """One motion hypothesis with independent isotropic driving noise."""

    name: Annotated[
        str,
        Field(pattern=r"\S", description="Mode identifier used by the switching law."),
    ]
    probability: Annotated[
        float, Field(ge=0, le=1, description="Initial probability of this hypothesis.")
    ]
    motion: Annotated[Motion, Field(description="Deterministic translation dynamics.")]
    driver: Annotated[
        Driver,
        Field(description="White driving noise on velocity, acceleration or jerk."),
    ] = "CWCA"
    spectral_density: Annotated[
        float,
        Field(
            ge=0,
            description="Per-axis world noise intensity in m²/s, m²/s³ or m²/s⁵ respectively.",
        ),
    ] = 0.0
    acceleration_std: Annotated[
        float | None,
        Field(
            ge=0,
            description="Independent residual acceleration prior std in m/s² for jerk driving.",
        ),
    ] = None
    algorithm: Annotated[
        MotionAlgorithm, Field(description="Prediction rule for this mode.")
    ] = "ekf"
    square_root: Annotated[
        bool, Field(description="Use factor-form prediction within this mode.")
    ] = False

    @model_validator(mode="after")
    def _check(self) -> Self:
        if (self.driver == "CWCJ") != (self.acceleration_std is not None):
            raise ValueError("provide acceleration_std exactly for CWCJ")
        if self.algorithm == "hybrid" and not isinstance(self.motion, Gravity):
            raise ValueError(
                "only gravity declares a hybrid partition among these models"
            )
        return self

    def initialize(self, prior: State) -> Mode:
        """Construct a runtime mode from a shared navigation marginal."""
        model: MotionModel
        if isinstance(self.motion, Bicycle):
            model = self.motion.controls
        elif isinstance(self.motion, Gravity):
            model = TranslationalDynamics(
                forces=(CentralGravity(mu=self.motion.mu),),
                substeps=self.motion.substeps,
            )
        elif isinstance(self.motion, Drag):
            model = QuadraticDrag(
                coefficient=self.motion.coefficient,
                wind=self.motion.wind,
                external_acceleration=self.motion.external_acceleration,
            )
        else:
            model = FreeChain()
        enter = (
            None
            if self.acceleration_std is None
            else partial(State.with_residual_acceleration, std=self.acceleration_std)
        )
        return Mode(
            name=self.name,
            probability=self.probability,
            model=model,
            state=prior if enter is None else enter(prior),
            enter=enter,
            process_noise=WhiteNoise(
                driver=self.driver, spectral_density=self.spectral_density
            ),
            algorithm=self.algorithm,
            square_root=self.square_root,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class NavigationSetup:
    """Initial bank and sensor assumptions ready for prediction and correction."""

    bank: Bank
    gyro_density: float
    gyro_walk_std: float
    accel_walk_std: float
    position_std: float | None
    lever_arm: hamilton.Vector
    velocity_std: float | None
    attitude_std: float | None

    def control(self, gyro: hamilton.Vector, *, dt: float) -> GyroControl:
        """Convert a held body rate and its interval to a prediction input."""
        if not isfinite(dt) or dt <= 0:
            raise ValueError("expected positive finite dt")
        return GyroControl(
            gyro=gyro,
            gyro_std=self.gyro_density / sqrt(dt),
            gyro_walk_std=self.gyro_walk_std,
            accel_walk_std=self.accel_walk_std,
        )

    def gps(self, position: hamilton.Vector) -> GpsPosition:
        """Build a world antenna observation in meters if configured."""
        if self.position_std is None:
            raise ValueError("GPS position sensor is not configured")
        return GpsPosition(
            position=position,
            lever_arm=self.lever_arm,
            covariance=np.eye(3) * self.position_std**2,
        )

    def velocity(self, velocity: hamilton.Vector) -> WorldVelocity:
        """Build a world velocity observation in m/s if configured."""
        if self.velocity_std is None:
            raise ValueError("velocity sensor is not configured")
        return WorldVelocity(
            velocity=velocity, covariance=np.eye(3) * self.velocity_std**2
        )

    def star(self, attitude: hamilton.Quaternion) -> StarTracker:
        """Build a Hamilton wxyz body-to-world observation if configured."""
        if self.attitude_std is None:
            raise ValueError("star tracker is not configured")
        return StarTracker(
            attitude=attitude, covariance=np.eye(3) * self.attitude_std**2
        )


class SensorConfig(Config, frozen=True):
    """Independent isotropic sensor noise and optional antenna offset."""

    gyro_density: Annotated[
        float, Field(ge=0, description="Gyro white noise amplitude in rad/√s.")
    ]
    gyro_walk_std: Annotated[
        float, Field(ge=0, description="Gyro bias walk in (rad/s)/√s.")
    ] = 0.0
    accel_walk_std: Annotated[
        float, Field(ge=0, description="Accelerometer bias walk in (m/s²)/√s.")
    ] = 0.0
    position_std: Annotated[
        float | None,
        Field(gt=0, description="GPS position standard deviation in meters."),
    ] = None
    lever_arm: Annotated[
        hamilton.Vector,
        Field(description="GPS antenna offset from the origin in body meters."),
    ] = (0.0, 0.0, 0.0)
    velocity_std: Annotated[
        float | None,
        Field(gt=0, description="World velocity standard deviation in m/s."),
    ] = None
    attitude_std: Annotated[
        float | None,
        Field(
            gt=0,
            description="Local star tracker angular standard deviation in radians.",
        ),
    ] = None

    def initialize(self, bank: Bank) -> NavigationSetup:
        """Pair sensor assumptions with a bank, including custom motion models."""
        return NavigationSetup(
            bank=bank,
            gyro_density=self.gyro_density,
            gyro_walk_std=self.gyro_walk_std,
            accel_walk_std=self.accel_walk_std,
            position_std=self.position_std,
            lever_arm=self.lever_arm,
            velocity_std=self.velocity_std,
            attitude_std=self.attitude_std,
        )


class NavigationConfig(Config, frozen=True):
    """Portable navigation configuration. Supply the initial estimate separately."""

    modes: Annotated[
        tuple[ModeConfig, ...],
        Field(
            min_length=1,
            description="Ordered motion hypotheses with their initial probabilities.",
        ),
    ]
    switching: Annotated[
        SwitchingConfig, Field(description="Named switching law or event schedule.")
    ]
    sensors: Annotated[
        SensorConfig, Field(description="Sensor noise strengths and antenna geometry.")
    ]

    @model_validator(mode="after")
    def _validate_bank(self) -> Self:
        names = {mode.name for mode in self.modes}
        policy = self.switching.policy
        rows = (
            policy.stages[0].policy.rows
            if isinstance(policy, Schedule)
            else policy.rows
        )
        if len(names) != len(self.modes) or names != {row.name for row in rows}:
            raise ValueError("mode names must be unique and match the switching graph")
        if abs(sum(mode.probability for mode in self.modes) - 1) > 1e-12:
            raise ValueError("initial probabilities must sum to one")
        return self

    def initialize(self, prior: State) -> NavigationSetup:
        """Compile once for a 15-error shared prior. No configuration parsing occurs during filtering."""
        if prior.dimension != 15:
            raise ValueError("expected a 15-error navigation prior")
        bank = Bank(
            modes=tuple(mode.initialize(prior) for mode in self.modes),
            switching=self.switching.runtime,
        )
        return self.sensors.initialize(bank)
