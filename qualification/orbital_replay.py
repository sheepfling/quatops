"""Inertial and free-fall competition for a geocentric IMU stream."""

from collections.abc import Iterable, Iterator
from dataclasses import replace
from typing import Annotated, Self

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from qualification._preintegration import statistics
from qualification.experiment import Inputs, Observation, Result
from qualification.imm_replay import Posterior, replay
from qualification.inertial import Inertial
from qualification.orbital import MU, gravity
from quatops_estimation.eskf import MotionModel, State, TranslationModel
from quatops_estimation.imm import Bank, Mode
from quatops_estimation.navigation_config import Gravity, ModeConfig, SensorConfig
from quatops_estimation.process_noise import WhiteNoise
from quatops_estimation.switching import ContinuousTimeMarkov

__all__ = ["OrbitalFilter"]

_MEASURED = "specific force"


class OrbitalFilter(BaseModel):
    """A joint navigation IMM with no dependency on vehicle or flight labels.

    Both modes estimate attitude and biases. Only one propagates translation
    with measured specific force. Above the gate that mode gets all the mass.
    """

    model_config = ConfigDict(
        frozen=True,
        extra="forbid",
        strict=True,
        allow_inf_nan=False,
        validate_default=True,
    )

    sensors: Annotated[
        SensorConfig,
        Field(description="Assumed receiver noise, bias walks and antenna location."),
    ]
    accel_density: Annotated[
        float, Field(ge=0, description="Accelerometer noise amplitude in (m/s²)√s.")
    ]
    accel_bias_std: Annotated[
        float,
        Field(
            gt=0, description="Initial per-axis acceleration bias uncertainty in m/s²."
        ),
    ]
    gyro_bias_std: Annotated[
        float,
        Field(gt=0, description="Initial per-axis gyro bias uncertainty in rad/s."),
    ]
    free_fall_limit: Annotated[
        float,
        Field(
            gt=0, description="Maximum measured specific force for free fall in m/s²."
        ),
    ] = 0.15
    enter_rate: Annotated[
        float,
        Field(
            gt=0, description="Transition rate into free fall per second when eligible."
        ),
    ] = 0.1
    leave_rate: Annotated[
        float, Field(gt=0, description="Transition rate out of free fall per second.")
    ] = 0.002

    @classmethod
    def from_profile(cls, profile: str, *, hz: int) -> Self:
        """Project a reference IMU onto isotropic noise and bias random walks.

        Average the three variances for each channel at the nominal cadence.
        Preserve the numerical assumptions when changing the simulated IMU.
        A deterministic bias prior would make the 15-state covariance singular.
        """
        if hz <= 0:
            raise ValueError("expected positive reference cadence")
        stats = statistics(profile, 1 / hz)
        accel, gyro, accel_walk, gyro_walk = np.sqrt(
            stats.joint.diagonal().reshape(4, 3).mean(axis=1) * hz
        )
        accel_bias, gyro_bias = np.sqrt(
            stats.initial_bias.diagonal().reshape(2, 3).mean(axis=1)
        )
        return cls(
            sensors=SensorConfig(
                gyro_density=gyro,
                gyro_walk_std=gyro_walk,
                accel_walk_std=accel_walk,
                position_std=3.0,
                velocity_std=0.15,
                attitude_std=0.005,
            ),
            accel_density=accel,
            accel_bias_std=accel_bias,
            gyro_bias_std=gyro_bias,
        )

    def replay[P](
        self, stream: Iterable[Observation[P]], *, initial: State
    ) -> Iterator[Result[P, Posterior]]:
        """Replay a contiguous stream from a supplied launch estimate."""
        coast = ModeConfig(
            name="gravity",
            probability=0.0,
            spectral_density=1e-6,
            motion=Gravity(kind="gravity", mu=MU),
        ).initialize(initial)
        measured = replace(
            coast,
            name=_MEASURED,
            probability=1.0,
            process_noise=WhiteNoise(driver="CWCA", spectral_density=1e-4),
        )
        switching = ContinuousTimeMarkov(
            names=(measured.name, coast.name),
            generator=np.array(
                [
                    [-self.enter_rate, self.enter_rate],
                    [self.leave_rate, -self.leave_rate],
                ]
            ),
        )
        bank = Bank(modes=(measured, coast), switching=switching)
        inertial = Inertial(gravity=gravity, accel_density=self.accel_density)

        def allowed(bank: Bank, inputs: Inputs) -> set[str] | None:
            return (
                {measured.name}
                if np.linalg.norm(inputs.force) > self.free_fall_limit
                else None
            )

        def motion(inputs: Inputs, mode: Mode) -> MotionModel | TranslationModel:
            if mode.name == measured.name:
                return inertial.model(mode.state, inputs)
            return mode.model

        return replay(
            stream, setup=self.sensors.initialize(bank), eligible=allowed, model=motion
        )
