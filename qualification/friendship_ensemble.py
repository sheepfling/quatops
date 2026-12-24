"""Paired full-flight IMU and return-model sensitivity trials."""

from argparse import ArgumentParser
from dataclasses import asdict, dataclass
from enum import StrEnum
from json import dumps
from math import hypot, log1p, sqrt
from typing import ClassVar

import numpy as np
from imu_error_model import AxisConfig, ImuConfig, ImuModel
from numpy.random import SeedSequence, default_rng
from scipy.spatial.transform import Rotation

from quatops.python import hamilton
from quatops_estimation.ensemble import Consistency, summary
from quatops_estimation.eskf import Nominal
from quatops_estimation.measurements import MeasurementModel

from . import friendship as flight
from ._imu_study import score
from .friendship import Conditions, DragModel, Phase

__all__ = ["Endpoint", "Statistics", "Study", "Switch", "Trial", "compare"]

_GYRO_BIAS, _GYRO_WALK, _GYRO_DENSITY = 1e-5, 1e-8, 2e-5
_ACCEL_BIAS, _ACCEL_WALK, _ACCEL_DENSITY = 0.02, 5e-5, 0.01
_IMU = ImuConfig(
    accelerometer=AxisConfig(
        turn_on_bias_std=_ACCEL_BIAS,
        bias_std=_ACCEL_WALK,
        white_noise_density=_ACCEL_DENSITY,
    ),
    gyroscope=AxisConfig(
        turn_on_bias_std=_GYRO_BIAS,
        bias_std=_GYRO_WALK,
        white_noise_density=_GYRO_DENSITY,
    ),
)
_FIX_STD = np.repeat([3.0, 0.15], 3)
_FIX_COV = np.diag(_FIX_STD**2)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class _SpecificForce(MeasurementModel):
    # Only gravity-only coast and constant body thrust compete here.
    dimension: ClassVar[int] = 3
    reading: np.ndarray
    dt: float

    def residual(self, point: Nominal) -> np.ndarray:
        error = self.reading - point.accel_bias
        params = point.parameters
        if "mass_kg" in params:
            thrust = np.array([params[f"thrust_{axis}"] for axis in "xyz"])
            # Interval average of reciprocal mass at 1 kg/s, given end mass.
            error -= thrust * (log1p(self.dt / params["mass_kg"]) / self.dt)
        return error


class Switch(StrEnum):
    """Competing hypotheses scored during return."""

    IGNITION = "ignition"
    CUTOFF = "cutoff"
    DRAG = "drag"
    DEPLOYMENT = "deployment"


_TARGET = {
    Switch.IGNITION: Phase.RETRO,
    Switch.CUTOFF: Phase.COAST,
    Switch.DRAG: Phase.ENTRY,
    Switch.DEPLOYMENT: Phase.CHUTE,
}


def _window(epoch: flight._Epoch) -> Switch | None:
    if epoch.phase == Phase.RETRO:
        return Switch.IGNITION
    if epoch.phase == Phase.ENTRY:
        return Switch.CUTOFF if epoch.available else Switch.DRAG
    if epoch.phase == Phase.CHUTE:
        return Switch.DEPLOYMENT
    return None


@dataclass(frozen=True, slots=True, kw_only=True)
class Endpoint:
    """Last available fix in a phase, with posterior error norms."""

    pv_nees: float
    attitude_nees: float
    pv_nis: float
    position_m: float
    velocity_m_s: float
    drag_coefficient: float | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class Trial:
    """One continuous flight, with missing detections recorded as None."""

    index: int
    conditions: Conditions
    endpoints: dict[Phase, Endpoint]
    delays_s: dict[Switch, float | None]
    premature_canopy: bool


def _gravity(point: flight._Point) -> np.ndarray:
    return -flight._MU * point.position / hypot(*point.position) ** 3


def _trial(seed: int, index: int, varied: bool, drag: DragModel) -> Trial:
    sensor, fix, density, thrust, mass = SeedSequence(seed, spawn_key=(index,)).spawn(5)
    conditions = (
        Conditions(
            density_scale=float(default_rng(density).uniform(0.95, 1.05)),
            thrust_n=float(default_rng(thrust).uniform(4950, 5050)),
            mass_kg=float(default_rng(mass).uniform(1490, 1510)),
        )
        if varied
        else Conditions()
    )
    rng = default_rng(fix)
    imu = ImuModel(_IMU, rng=default_rng(sensor))
    velocity = np.zeros(3)
    imu.measure(0.0, velocity, np.eye(3))
    bank = flight._initial(drag=drag, accel_std=_ACCEL_BIAS, gyro_std=_GYRO_BIAS)
    previous = flight._ascent(0.0)
    seconds = 0.0
    endpoints: dict[Phase, Endpoint] = {}
    delays: dict[Switch, float | None] = dict.fromkeys(Switch)
    elapsed = dict.fromkeys(Switch, 0.0)
    premature = False
    for epoch in flight._history(conditions):
        truth, dt = epoch.truth, epoch.dt
        seconds += dt
        rotation = Rotation.from_rotvec([0.0, 0.0, truth.angle])
        if epoch.phase != Phase.COAST:
            velocity = (
                velocity
                + (truth.velocity - previous.velocity)
                - dt / 2 * (_gravity(previous) + _gravity(truth))
            )
        previous = truth
        sample = imu.measure(seconds, velocity, rotation.as_matrix())
        active = flight._eligible(bank, epoch.available)
        bank = flight._predict(
            bank,
            available=active,
            dt=dt,
            boost=epoch.boost,
            gyro=sample.angular_rate,
            gyro_std=_GYRO_DENSITY / sqrt(dt),
            gyro_walk_std=_GYRO_WALK,
            accel_walk_std=_ACCEL_WALK,
        )
        if set(active) <= {Phase.COAST, Phase.RETRO}:
            bank = bank.update(
                _SpecificForce(
                    reading=np.asarray(sample.acceleration),
                    dt=dt,
                    covariance=np.eye(3) * _ACCEL_DENSITY**2 / dt,
                )
            )
        if epoch.fix:
            pv = np.concatenate([truth.position, truth.velocity])
            observation = pv + rng.normal(size=6) * _FIX_STD
            prior = bank.estimate()
            innovation = observation - np.concatenate([prior.position, prior.velocity])
            bank = bank.observe_position(observation[:3], std=3.0).observe_velocity(
                observation[3:], std=0.15
            )
            state = bank.estimate()
            error = pv - np.concatenate([state.position, state.velocity])
            estimate = Rotation.from_quat(hamilton.to_xyzw(state.attitude))
            endpoints[epoch.phase] = Endpoint(
                drag_coefficient=next(
                    m.state.parameters.get("drag")
                    for m in bank.modes
                    if m.name == epoch.phase
                ),
                pv_nis=score(innovation, prior.covariance[:6, :6] + _FIX_COV),
                pv_nees=score(error, state.covariance[:6, :6]),
                attitude_nees=score(
                    (estimate.inv() * rotation).as_rotvec(), state.covariance[6:9, 6:9]
                ),
                position_m=hypot(*error[:3]),
                velocity_m_s=hypot(*error[3:]),
            )
        switch = _window(epoch)
        if switch is not None:
            elapsed[switch] += dt
            weights = {m.name: m.probability for m in bank.modes}
            if switch == Switch.DRAG and weights[Phase.CHUTE] >= 0.9:
                premature = True
            if switch == Switch.DRAG and Phase.COAST not in active:
                continue
            target = _TARGET[switch]
            if (
                len(active) > 1
                and target in active
                and delays[switch] is None
                and weights[target] >= 0.9
            ):
                delays[switch] = elapsed[switch]
    return Trial(
        index=index,
        conditions=conditions,
        endpoints=endpoints,
        delays_s=delays,
        premature_canopy=premature,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class Statistics:
    """Across-trial consistency at a single phase endpoint."""

    pv_nees: Consistency
    attitude_nees: Consistency
    pv_nis: Consistency


@dataclass(frozen=True, slots=True, kw_only=True)
class Study:
    """Independent flights for one return scenario."""

    trials: list[Trial]
    consistency: dict[Phase, Statistics]
    detections: dict[Switch, int]


def _study(trials: list[Trial]) -> Study:
    stats = {}
    for phase in Phase:
        rows = [t.endpoints[phase] for t in trials]
        stats[phase] = Statistics(
            pv_nees=summary([r.pv_nees for r in rows], 6),
            attitude_nees=summary([r.attitude_nees for r in rows], 3),
            pv_nis=summary([r.pv_nis for r in rows], 6),
        )
    return Study(
        trials=trials,
        consistency=stats,
        detections={s: sum(t.delays_s[s] is not None for t in trials) for s in Switch},
    )


def compare(
    *,
    seed: int = 41,
    trials: int = 4,
    first_trial: int = 0,
    drag: DragModel = DragModel.FIXED,
) -> dict[str, Study]:
    """Pair nominal and independently perturbed returns by trial index."""
    if trials < 1 or first_trial < 0:
        raise ValueError("expected positive trials and nonnegative first_trial")
    drag = DragModel(drag)
    return {
        name: _study(
            [
                _trial(seed, i, varied, drag)
                for i in range(first_trial, first_trial + trials)
            ]
        )
        for name, varied in [("nominal", False), ("varied", True)]
    }


def _main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--first-trial", type=int, default=0)
    parser.add_argument("--trials", type=int, default=4)
    parser.add_argument(
        "--drag", type=DragModel, choices=list(DragModel), default=DragModel.FIXED
    )
    args = parser.parse_args()
    reports = compare(**vars(args))
    print(
        dumps(
            {
                "seed": args.seed,
                "drag": args.drag,
                **{name: asdict(value) for name, value in reports.items()},
            },
            allow_nan=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    _main()
