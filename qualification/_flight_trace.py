"""Numeric, pickle-free flight records. One row per completed navigation block."""

from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from qualification._canopy import SWING, TREND, WIND, CanopySwitching
from qualification._imu_study import score
from qualification._preintegration import Integration
from qualification.friendship import EntryModels, FlightRates
from qualification.friendship_imu import Aiding, Mission, Sample
from qualification.imm_replay import Posterior
from qualification.imm_scores import Errors
from quatops.python import hamilton
from quatops_estimation.eskf import State
from quatops_estimation.imm import Bank, Mode
from quatops_estimation.inference import Update


@dataclass(frozen=True, slots=True, kw_only=True)
class _Epoch:
    seconds: float
    phase: str
    phase_seconds: float
    delta_rotation_wxyz: np.ndarray
    delta_velocity: np.ndarray
    delta_position: np.ndarray
    integration_variance: np.ndarray
    swing_support_s: float
    attitude_xyzw: np.ndarray
    body_rate: np.ndarray
    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    imu_acceleration: np.ndarray
    model_acceleration: np.ndarray
    bias: np.ndarray
    error: np.ndarray
    covariance: np.ndarray
    prior: np.ndarray
    posterior: np.ndarray
    force_log_likelihood: np.ndarray
    force_nis: np.ndarray
    parameters: np.ndarray
    parameter_std: np.ndarray
    pv_white: np.ndarray
    star_white: np.ndarray
    pv_nees: float
    attitude_nees: float
    joint_nees: float


class Recorder:
    def __init__(self, bank: Bank) -> None:
        self.names = [m.name for m in bank.modes]
        self.parameter_names: tuple[str, ...] = (
            "drag",
            "thrust_x",
            "thrust_y",
            "thrust_z",
            "mass_kg",
            "vtc_v",
            "vtc_t",
            "vtc_c",
        )
        if "chute/wind" in self.names:
            self.parameter_names += (*WIND, *TREND, *SWING)
        self.rows: list[_Epoch] = []
        self.force: list[Update[Mode]] = []
        self.prediction = bank

    def predict(self, bank: Bank) -> None:
        self.prediction = bank
        self.force.clear()

    def record(
        self,
        *,
        sample: Sample,
        estimate: Posterior,
        errors: Errors,
        start: State,
        dt: float,
        rotation: hamilton.Quaternion,
        impulse: np.ndarray,
        integration: Integration | None,
        acceleration: np.ndarray,
    ) -> None:
        assert sample.bias is not None
        if errors.pv_nees is None or errors.attitude_nees is None:
            raise np.linalg.LinAlgError(
                "flight traces require nonsingular PV and attitude covariance"
            )
        bank = estimate.bank
        state = estimate.state
        error = np.concatenate(
            [
                errors.pv,
                errors.angle,
                sample.bias[:3] - state.accel_bias,
                sample.bias[3:] - state.gyro_bias,
            ]
        )
        p = state.covariance
        loglike = np.full(len(self.names), np.nan)
        nis = loglike.copy()
        for result in self.force:
            i = self.names.index(result.state.name)
            loglike[i] = result.log_likelihood
            nis[i] = result.nis
        params = np.full((len(self.names), len(self.parameter_names)), np.nan)
        std = params.copy()
        for i, m in enumerate(bank.modes):
            if m.probability:
                for k, (name, value) in enumerate(
                    m.state.parameters.items(),
                    start=m.state.dimension - len(m.state.parameters),
                ):
                    col = self.parameter_names.index(name)
                    params[i, col] = value
                    std[i, col] = np.sqrt(m.state.covariance[k, k])
        self.rows.append(
            _Epoch(
                seconds=sample.seconds,
                phase=sample.phase.value,
                phase_seconds=sample.phase_seconds,
                delta_rotation_wxyz=np.asarray(rotation),
                delta_velocity=impulse,
                delta_position=integration.displacement
                if integration
                else np.full(3, np.nan),
                integration_variance=np.diag(integration.covariance)
                if integration
                else np.full(15, np.nan),
                swing_support_s=self.prediction.switching.support_s
                if isinstance(self.prediction.switching, CanopySwitching)
                else 0.0,
                position=sample.position,
                attitude_xyzw=sample.attitude.as_quat(),
                body_rate=sample.body_rate
                if sample.body_rate is not None
                else np.full(3, np.nan),
                velocity=sample.velocity,
                acceleration=acceleration,
                imu_acceleration=estimate.acceleration,
                model_acceleration=np.subtract(
                    self.prediction.estimate().velocity, start.velocity
                )
                / dt,
                bias=sample.bias,
                error=error,
                covariance=p,
                prior=np.array([m.probability for m in self.prediction.modes]),
                posterior=np.array([m.probability for m in bank.modes]),
                force_log_likelihood=loglike,
                force_nis=nis,
                parameters=params,
                parameter_std=std,
                pv_white=estimate.pv_white
                if estimate.pv_white is not None
                else np.full(6, np.nan),
                star_white=estimate.star_white
                if estimate.star_white is not None
                else np.full(3, np.nan),
                pv_nees=errors.pv_nees,
                attitude_nees=errors.attitude_nees,
                joint_nees=score(error, p),
            )
        )

    def save(
        self,
        path: Path,
        mission: Mission,
        *,
        rates: FlightRates,
        algorithm: str,
        square_root: bool,
        profile_noise: bool,
        entry_models: EntryModels,
        blind: bool,
        adaptive_intervals: bool,
        canopy_noise: float,
        canopy_force_floor: float | None,
        adaptive_canopy: bool = False,
        coupled_canopy: bool = False,
        early_entry: bool = False,
        schedule: Aiding = Aiding.STANDARD,
        noise_profile: str | None = None,
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        columns = {
            f.name: np.asarray([getattr(row, f.name) for row in self.rows])
            for f in fields(_Epoch)
        }
        with path.open("wb") as stream:
            np.savez_compressed(
                stream,
                allow_pickle=False,
                **columns,
                modes=np.asarray(self.names, dtype=str),
                parameter_names=np.asarray(self.parameter_names),
                seed=mission.seed,
                vehicle=mission.vehicle_json(),
                hz=mission.hz,
                star_min_altitude_m=mission.star_min_altitude_m,
                orbits=mission.orbits,
                profile=mission.profile,
                algorithm=algorithm,
                square_root=square_root,
                profile_noise=profile_noise,
                phase_refresh=rates.phase,
                mode_refresh=rates.drag,
                version=4,
                powered=mission.powered,
                entry_models=entry_models.value,
                blind=blind,
                adaptive_intervals=adaptive_intervals,
                adaptive_canopy=adaptive_canopy,
                coupled_canopy=coupled_canopy,
                early_entry=early_entry,
                schedule=schedule.value,
                noise_profile=noise_profile or "",
                canopy_noise=canopy_noise,
                canopy_force_floor=canopy_force_floor or 0.0,
                lifting=mission.lifting,
                inflation_s=mission.inflation_s,
                canopy_stress=str(mission.canopy_stress),
                canopy_profile=mission.canopy_profile.to_json()
                if mission.canopy_profile
                else "",
            )
