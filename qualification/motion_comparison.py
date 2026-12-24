"""Compare ESKF models on paired trials at the end of an aiding outage."""

from argparse import ArgumentParser
from dataclasses import asdict, dataclass
from json import dumps
from math import log1p, sqrt
from typing import Literal, get_args

import numpy as np
from numpy.random import SeedSequence, default_rng
from scipy.spatial.transform import Rotation

from qualification import _imu_study as study
from qualification._imu_study import Consistency
from quatops.python import hamilton
from quatops_estimation import eskf, motion
from quatops_estimation.aerodynamics import Aerodynamics

__all__ = ["Comparison", "Model", "Result", "Trajectory", "compare"]

type Trajectory = Literal["coast", "jerk", "drag", "acceleration"]
type Model = Literal["PV", "PVA", "PVAJ", "drag", "IMU"]
_HZ = 10
_V0 = np.array([14.0, 3.0, -1.0])
_ACCEL_STD = 0.6
_JERK_STD = 0.3
_DRAG = 0.012
_DRAG_STD = 0.002
_AID_STD = np.repeat([study.POSITION_STD, study.VELOCITY_STD], 3)


@dataclass(frozen=True, slots=True, kw_only=True)
class Result:
    """Terminal vector RMS errors, predicted position RMS and consistency scores."""

    trajectory: Trajectory
    model: Model
    position_rmse_m: float
    predicted_position_rms_m: float
    velocity_rmse_m_s: float
    attitude_rmse_rad: float
    nees: Consistency
    nis: Consistency


@dataclass(frozen=True, slots=True, kw_only=True)
class Comparison:
    """One row per trajectory and estimator, averaged over independent seeds."""

    seed: int
    trials: int
    outage_seconds: int
    results: list[Result]


@dataclass(frozen=True, slots=True, kw_only=True)
class _Score:
    position_squared: float
    position_variance: float
    velocity_squared: float
    angle_squared: float
    nees: float
    nis: float


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class _Path:
    trajectory: Trajectory
    acceleration: np.ndarray
    jerk: np.ndarray
    drag: float

    def at(self, t: float) -> np.ndarray:
        # Analytic truth, independent of the filter transition and RK4 integrator.
        if self.trajectory == "drag":
            rate = self.drag * float(np.linalg.norm(_V0))
            distance = log1p(rate * t) / rate if rate else t
            return np.concatenate([distance * _V0, _V0 / (1 + rate * t)])
        p = t * _V0
        v = _V0
        if self.trajectory in ("jerk", "acceleration"):
            p = p + 0.5 * t**2 * self.acceleration
            v = v + t * self.acceleration
        if self.trajectory == "jerk":
            p = p + t**3 / 6 * self.jerk
            v = v + 0.5 * t**2 * self.jerk
        return np.concatenate([p, v])


def _score(
    state: eskf.State, truth: np.ndarray, attitude: Rotation, observation: np.ndarray
) -> _Score:
    pv = np.concatenate([state.position, state.velocity])
    estimate = Rotation.from_quat(hamilton.to_xyzw(state.attitude))
    angle = (estimate.inv() * attitude).as_rotvec()
    error = np.concatenate([truth - pv, angle])
    p = state.covariance[:9, :9]
    return _Score(
        position_squared=float(error[:3] @ error[:3]),
        position_variance=float(np.trace(p[:3, :3])),
        velocity_squared=float(error[3:6] @ error[3:6]),
        angle_squared=float(angle @ angle),
        nees=study.score(error, p),
        nis=study.score(observation - pv, p[:6, :6] + np.diag(_AID_STD**2)),
    )


def _trial(
    seed: SeedSequence, trajectory: Trajectory, outage_seconds: int
) -> dict[Model, _Score]:
    sensor, initial, aiding, dynamics = seed.spawn(4)
    rng = default_rng(dynamics)
    path = _Path(
        trajectory=trajectory,
        acceleration=rng.normal(0, _ACCEL_STD, 3),
        jerk=rng.normal(0, _JERK_STD, 3),
        drag=float(rng.normal(_DRAG, _DRAG_STD)),
    )
    imu = study.navigation_imu(sensor)
    measurements = default_rng(aiding)
    imu.measure(0.0, _V0, np.eye(3))
    base = study.navigation_initial(default_rng(initial), velocity=_V0)
    accelerating = base.with_residual_acceleration(std=_ACCEL_STD)
    maneuver = motion.ConstantJerk()
    air = Aerodynamics(representation="scalar", coefficient=_DRAG, density=1.0)
    states: dict[Model, eskf.State] = {
        "PV": base,
        "PVA": accelerating,
        "PVAJ": maneuver.initialize(accelerating, prior=np.eye(3) * _JERK_STD**2),
        "drag": air.initialize(base, prior=np.array([[_DRAG_STD**2]])),
        "IMU": base,
    }
    models: dict[Model, eskf.TranslationModel] = {
        "PV": motion.free_chain,
        "PVA": motion.free_chain,
        "PVAJ": maneuver,
        "drag": air,
    }
    end = (2 + outage_seconds) * _HZ
    for k in range(1, end + 1):
        t = k / _HZ
        pv = path.at(t)
        rotation = Rotation.from_rotvec(t * study.RATE)
        sample = imu.measure(t, pv[3:] + t * study.UP, rotation.as_matrix())
        gyro_std = study.GYRO_DENSITY / sqrt(sample.dt)
        for name, model in models.items():
            states[name] = eskf.predict_motion(
                states[name],
                model=model,
                gyro=sample.angular_rate,
                dt=sample.dt,
                gyro_std=gyro_std,
                gyro_walk_std=study.BIAS_WALK,
                accel_walk_std=study.ACCEL_WALK,
            )
        states["IMU"] = eskf.predict(
            states["IMU"],
            gyro=sample.angular_rate,
            accel=sample.acceleration,
            gravity=-study.UP,
            dt=sample.dt,
            gyro_std=gyro_std,
            gyro_walk_std=study.BIAS_WALK,
            accel_walk_std=study.ACCEL_WALK,
            accel_std=study.ACCEL_DENSITY / sqrt(sample.dt),
        )
        if k == end:
            break
        if k <= 2 * _HZ and k % 2 == 0:
            observation = pv + measurements.normal(0, _AID_STD)
            for name, state in states.items():
                corrected = eskf.observe_position(
                    state, observation[:3], std=study.POSITION_STD
                )
                states[name] = eskf.observe_velocity(
                    corrected, observation[3:], std=study.VELOCITY_STD
                )
    # One independent innovation per trial before either terminal correction.
    terminal = pv + measurements.normal(0, _AID_STD)
    return {
        name: _score(state, pv, rotation, terminal) for name, state in states.items()
    }


def compare(
    *, trials: int = 50, seed: int = 2027, outage_seconds: int = 2
) -> Comparison:
    """Compare the same five predictors after two seconds of position/velocity aiding."""
    if (
        type(trials) is not int
        or trials < 1
        or type(outage_seconds) is not int
        or outage_seconds < 1
    ):
        raise ValueError("trials and outage_seconds must be positive integers")
    results = []
    trajectories = get_args(Trajectory.__value__)
    for trajectory, stream in zip(
        trajectories, SeedSequence(seed).spawn(len(trajectories)), strict=True
    ):
        runs = [
            _trial(child, trajectory, outage_seconds) for child in stream.spawn(trials)
        ]
        for model in get_args(Model.__value__):
            samples = [run[model] for run in runs]
            results.append(
                Result(
                    trajectory=trajectory,
                    model=model,
                    position_rmse_m=sqrt(
                        sum(s.position_squared for s in samples) / trials
                    ),
                    predicted_position_rms_m=sqrt(
                        sum(s.position_variance for s in samples) / trials
                    ),
                    velocity_rmse_m_s=sqrt(
                        sum(s.velocity_squared for s in samples) / trials
                    ),
                    attitude_rmse_rad=sqrt(
                        sum(s.angle_squared for s in samples) / trials
                    ),
                    nees=study.summary([s.nees for s in samples], 9),
                    nis=study.summary([s.nis for s in samples], 6),
                )
            )
    return Comparison(
        seed=seed, trials=trials, outage_seconds=outage_seconds, results=results
    )


def _main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--outage-seconds", type=int, default=2)
    args = parser.parse_args()
    try:
        report = compare(
            trials=args.trials, seed=args.seed, outage_seconds=args.outage_seconds
        )
    except ValueError as exc:
        parser.error(str(exc))
    print(dumps(asdict(report), allow_nan=False, indent=2))


if __name__ == "__main__":
    _main()
