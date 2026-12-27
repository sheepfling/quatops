"""Run a continuous Shuttle experiment and record its navigation diagnostics."""

from collections.abc import Iterator
from dataclasses import asdict, dataclass, fields, replace
from itertools import groupby
from json import dumps
from pathlib import Path
from typing import Annotated, Self

import numpy as np
from numpy.random import SeedSequence, default_rng
from pydantic import BaseModel, ConfigDict, Field
from scipy.optimize import root

from qualification._imu_study import navigation_initial
from qualification.experiment import Experiment, Result, Sample, Sensors
from qualification.imm_replay import Posterior
from qualification.imm_scores import Errors, Segment, Statistics
from qualification.orbital import RADIUS, surface_velocity
from qualification.orbital_replay import OrbitalFilter
from qualification.shuttle import Phase, Shuttle
from qualification.winged import Runway, Touchdown
from quatops.python import hamilton
from quatops_estimation.eskf import State

__all__ = ["FlightScore", "Study", "run"]


_INSTRUMENTS = Sensors()


def _reference_navigation() -> OrbitalFilter:
    return OrbitalFilter.from_profile(_INSTRUMENTS.profile, hz=_INSTRUMENTS.hz)


class Study(BaseModel):
    """Replayable vehicle, instrument, estimator and scoring settings."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
        validate_default=True,
        allow_inf_nan=False,
    )

    vehicle: Annotated[
        Shuttle, Field(description="Stack, orbiter and flight plan.")
    ] = Shuttle()
    sensors: Annotated[
        Sensors, Field(description="Simulated IMU and receiver settings.")
    ] = _INSTRUMENTS
    navigation: Annotated[
        OrbitalFilter, Field(description="Independent estimator assumptions.")
    ] = Field(default_factory=_reference_navigation)
    runway: Annotated[
        Runway, Field(description="Fixed strip used only to score contact.")
    ] = Runway()
    star_min_altitude_m: Annotated[
        float,
        Field(
            ge=0,
            description="Minimum geometric height for tracker availability in meters.",
        ),
    ] = 80000.0
    seed: Annotated[
        int,
        Field(
            ge=0,
            description="Root seed for independent initialization and sensor draws.",
        ),
    ] = 81889

    def refit(self, *, aim_m: float = 670.0) -> Self:
        """Return a new study after locally fitting a *synthetic* flight plan.

        Vary only the phasing coast and first reversal speed to reach the
        centerline at aim_m past the threshold. Each trial integrates the
        original launch and entry equations. This offline fit can fail if
        the current plan is too far from a feasible solution.
        """
        if not 0 < aim_m < self.runway.length_m:
            raise ValueError("aim point must be inside the strip")
        plan = self.vehicle.plan

        def candidate(x: np.ndarray) -> Shuttle:
            approach = replace(plan.approach, first_reversal_m_s=float(x[1]))
            return replace(
                self.vehicle,
                plan=replace(plan, phasing_s=float(x[0]), approach=approach),
            )

        def residual(x: np.ndarray) -> np.ndarray:
            c = candidate(x).contact(self.runway)
            return np.array([c.along_m - aim_m, c.cross_m])

        fit = root(
            residual,
            [plan.phasing_s, plan.approach.first_reversal_m_s],
            options={"eps": 1.0e-9, "xtol": 1.0e-7, "maxfev": 25},
        )
        distance = min(
            1.0, aim_m, self.runway.length_m - aim_m, self.runway.width_m / 2
        )
        if not fit.success or not np.linalg.norm(fit.fun) < distance:
            raise ArithmeticError(
                f"could not fit this approach, final offset {fit.fun} m"
            )
        # All changes went through the frozen dataclass constructors above.
        return self.model_copy(update={"vehicle": candidate(fit.x)})

    def experiment(self) -> Experiment[Phase]:
        """Pair the trajectory with instruments, masking only low tracker fixes."""

        def withheld(sample: Sample[Phase], star: bool) -> bool:
            return star and bool(
                np.linalg.norm(sample.position) < RADIUS + self.star_min_altitude_m
            )

        return Experiment(
            trajectory=self.vehicle, sensors=self.sensors, withheld=withheld
        )

    def prior(self) -> State:
        """Perturb the known pad position, rotating velocity and pad attitude."""
        pad = self.vehicle.initial_position
        initial = navigation_initial(
            default_rng(SeedSequence(self.seed, spawn_key=(1,))),
            velocity=surface_velocity(pad),
            accel_bias_std=self.navigation.accel_bias_std,
            gyro_bias_std=self.navigation.gyro_bias_std,
        )
        attitude = hamilton.from_xyzw(self.vehicle.initial_attitude.as_quat())
        return replace(
            initial,
            position=tuple(pad + initial.position),
            attitude=hamilton.multiply(attitude, initial.attitude),
        )

    def replay(self) -> Iterator[Result[Phase, Posterior]]:
        """Start the navigation filter once at launch and stream through touchdown."""
        return self.navigation.replay(
            self.experiment().observations(seed=self.seed), initial=self.prior()
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class FlightScore:
    """Geometric contact and elapsed-time navigation scores for each arc."""

    contact: Touchdown
    flight: Segment[str]
    segments: list[Segment[Phase]]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class _Epoch:
    seconds: float
    phase: str
    dt: float
    position: np.ndarray
    velocity: np.ndarray
    acceleration: np.ndarray
    attitude_xyzw: np.ndarray
    body_rate: np.ndarray
    gyro: np.ndarray
    force: np.ndarray
    gps: np.ndarray
    star_wxyz: np.ndarray
    estimate_wxyz: np.ndarray
    accel_bias: np.ndarray
    gyro_bias: np.ndarray
    error: np.ndarray
    acceleration_error: np.ndarray
    variance: np.ndarray
    attitude_covariance: np.ndarray
    pv_nees: float
    attitude_nees: float
    pv_nis: float
    star_nis: float
    posterior: np.ndarray


def _nis(innovation: np.ndarray | None) -> float:
    return np.nan if innovation is None else float(innovation @ innovation)


def _record(row: Result[Phase, Posterior], error: Errors) -> _Epoch:
    sample = row.reference
    estimate = row.estimate
    covariance = estimate.state.covariance
    if error.pv_nees is None or error.attitude_nees is None:
        raise ArithmeticError("singular navigation marginal")
    if sample.body_rate is None:
        raise ValueError("expected Shuttle body rates")
    return _Epoch(
        seconds=sample.seconds,
        phase=sample.phase.value,
        dt=sample.dt,
        position=sample.position,
        velocity=sample.velocity,
        acceleration=sample.acceleration,
        attitude_xyzw=sample.attitude.as_quat(),
        body_rate=sample.body_rate,
        gyro=row.inputs.gyro,
        force=row.inputs.force,
        gps=np.concatenate([row.inputs.fix.position, row.inputs.fix.velocity])
        if row.inputs.fix
        else np.full(6, np.nan),
        star_wxyz=np.asarray(row.inputs.star)
        if row.inputs.star is not None
        else np.full(4, np.nan),
        estimate_wxyz=np.asarray(estimate.state.attitude),
        accel_bias=np.asarray(estimate.state.accel_bias),
        gyro_bias=np.asarray(estimate.state.gyro_bias),
        error=np.concatenate([error.pv, error.angle]),
        acceleration_error=sample.acceleration - estimate.acceleration,
        variance=covariance.diagonal().copy(),
        attitude_covariance=covariance[6:9, 6:9].copy(),
        pv_nees=error.pv_nees,
        attitude_nees=error.attitude_nees,
        pv_nis=_nis(estimate.pv_white),
        star_nis=_nis(estimate.star_white),
        posterior=np.array([m.probability for m in estimate.bank.modes]),
    )


def run(study: Study, *, output: Path | None = None) -> FlightScore:
    """Check every fused covariance and optionally persist all endpoints and inputs.

    The trace uses SI, reference minus estimate errors and NaN for absent
    receiver innovations. The runway has no role in propagation or correction.
    """
    flight = Statistics()
    segments = []
    epochs = []
    for phase, rows in groupby(study.replay(), key=lambda r: r.reference.phase):
        totals = Statistics()
        for row in rows:
            covariance = row.estimate.state.covariance
            if not np.all(np.isfinite(covariance)):
                raise ArithmeticError("nonfinite navigation covariance")
            np.linalg.cholesky(covariance)
            error = totals.add(
                row.reference,
                row.estimate,
                dt=row.inputs.dt,
                acceleration=row.reference.acceleration,
            )
            if output is not None:
                epochs.append(_record(row, error))
        flight.extend(totals)
        segments.append(totals.summary(phase))
    final = row.reference
    contact = study.runway.contact(final.position, final.velocity, final.seconds)
    score = FlightScore(
        contact=contact, flight=flight.summary("flight"), segments=segments
    )
    if output is not None:
        output.mkdir(parents=True, exist_ok=True)
        settings = study.model_dump_json(indent=2)
        np.savez_compressed(
            output / "trace.npz",
            allow_pickle=False,
            study=settings,
            modes=[m.name for m in row.estimate.bank.modes],
            **{
                f.name: np.asarray([getattr(e, f.name) for e in epochs])
                for f in fields(_Epoch)
            },
        )
        (output / "study.json").write_text(settings + "\n", encoding="utf-8")
        (output / "scores.json").write_text(
            dumps(asdict(score), indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
    return score
