"""Compare gyro-driven and latent body-rate filters on a shared powered flight."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path

import numpy as np

from qualification import friendship as flight
from qualification import friendship_imu as replay
from qualification._preintegration import statistics
from qualification.friendship_imu import Aiding, Mission
from quatops.python import hamilton
from quatops_estimation import eskf, filtering
from quatops_estimation.angular import (
    AngularModel,
    ConstantAngularAcceleration,
    ConstantRate,
    RigidBody,
)
from quatops_estimation.measurements import StarTracker

__all__ = ["Predictor", "capture", "compare"]


class Predictor(StrEnum):
    """Rotational law used throughout the replay."""

    GYRO = "gyro"
    RATE = "constant-rate"
    ACCEL = "angular-acceleration"
    RIGID = "rigid-body"


class _Stationary(eskf.MotionModel):
    """Leave unused translation coordinates unchanged for attitude-only comparisons."""

    def __call__(self, state: eskf.Nominal, dt: float) -> eskf.TranslationStep:
        return eskf.TranslationStep(
            position=state.position,
            velocity=state.velocity,
            parameters=state.parameters,
            jacobian=np.eye(state.dimension)[np.r_[0:6, 15 : state.dimension]],
        )

    def acceleration(self, state: eskf.Nominal) -> hamilton.Vector:
        return (0.0, 0.0, 0.0)


_FIXED = _Stationary()
_RATE_KEYS = ("omega_x", "omega_y", "omega_z")
_SENSOR_AXES = [3, 4, 5, 9, 10, 11]


def capture(
    path: Path, mission: Mission, *, schedule: Aiding = Aiding.STANDARD
) -> None:
    """Write the shared sensor stream and independent scoring truth in SI units."""
    if not mission.powered:
        raise ValueError("body rate truth requires powered flight")
    aiding = replay._Aiding(mission, schedule)
    seconds: list[float] = []
    steps: list[float] = []
    phase: list[str] = []
    altitude: list[float] = []
    angles: list[hamilton.Quaternion] = []
    stars: list[hamilton.Quaternion] = []
    rates: list[np.ndarray] = []
    gyros: list[np.ndarray] = []
    for s in replay.samples(mission):
        assert s.body_rate is not None
        seconds.append(s.seconds)
        steps.append(s.dt)
        phase.append(s.phase.value)
        altitude.append(float(np.linalg.norm(s.position) - flight._R))
        angles.append(hamilton.from_xyzw(s.attitude.as_quat()))
        rates.append(s.body_rate)
        gyros.append(s.gyro)
        star = aiding.star(s)
        stars.append(star if star is not None else (np.nan, np.nan, np.nan, np.nan))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as output:
        np.savez_compressed(
            output,
            allow_pickle=False,
            seconds=seconds,
            dt=steps,
            phase=phase,
            altitude=altitude,
            truth_wxyz=angles,
            body_rate=rates,
            gyro=gyros,
            star_wxyz=stars,
            profile=mission.profile,
            seed=mission.seed,
            hz=mission.hz,
            star_min_altitude_m=mission.star_min_altitude_m,
            schedule=schedule.value,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class _Trial:
    directory: Path
    predictor: Predictor
    acceleration_density: float
    jerk_density: float

    def law(self) -> AngularModel | None:
        if self.predictor == Predictor.GYRO:
            return None
        if self.predictor == Predictor.ACCEL:
            return ConstantAngularAcceleration(spectral_density=self.jerk_density)
        if self.predictor == Predictor.RIGID:
            return RigidBody(
                inertia=(620.0, 850.0, 740.0),
                spectral_density=self.acceleration_density,
            )
        return ConstantRate(spectral_density=self.acceleration_density)


def _control(
    state: eskf.State, gyro: np.ndarray, dt: float, noise: np.ndarray
) -> eskf.State:
    step = eskf.motion_dynamics(
        state,
        translation=_FIXED(state, dt),
        gyro=gyro,
        dt=dt,
        gyro_std=0.0,
        gyro_walk_std=0.0,
        accel_walk_std=0.0,
    )
    assert step.transition is not None and step.gyro_jacobian is not None
    g = np.hstack((-step.gyro_jacobian / dt, np.eye(state.dimension, 3, k=-12)))
    return eskf.with_covariance(
        step.point,
        step.transition @ state.covariance @ step.transition.T + g @ noise @ g.T,
    )


def _fly(trial: _Trial) -> None:
    with np.load(trial.directory / "sensors.npz", allow_pickle=False) as data:
        profile = str(data["profile"])
        state = replay._initial_state(int(data["seed"]))
        steps = data["dt"]
        gyros = data["gyro"]
        stars = data["star_wxyz"]
        prior = statistics(profile, 1 / int(data["hz"])).initial_bias
    p = state.covariance.copy()
    p[12:15, 12:15] = prior[3:, 3:]
    state = replace(state, covariance=p)
    law = trial.law()
    n = len(steps)
    attitude = np.empty((n, 4))
    angle_covariance = np.empty((n, 3, 3))
    interval_rate = np.empty((n, 3))
    rate = np.full((n, 3), np.nan)
    rate_covariance = np.full((n, 3, 3), np.nan)
    star_nis = np.full(n, np.nan)
    gyro_nis = np.full(n, np.nan)
    if law is not None:
        state = law.initialize(
            state,
            rate=(0.0, 0.0, 0.0),
            acceleration=(0.0, 0.0, 0.0) if law.estimates_acceleration else None,
            prior=np.eye(6 if law.estimates_acceleration else 3) * 0.01,
        )
    for i, (dt, gyro, star) in enumerate(zip(steps, gyros, stars, strict=True)):
        noise = statistics(profile, round(float(dt), 12)).joint[
            np.ix_(_SENSOR_AXES, _SENSOR_AXES)
        ]
        if law is None:
            interval_rate[i] = gyro - state.gyro_bias
            state = _control(state, gyro, dt, noise)
        else:
            update = law.predict_increment(
                state,
                model=_FIXED,
                dt=dt,
                delta_angle=tuple(dt * gyro),
                gyro_noise=noise,
            )
            state = update.state
            interval_rate[i] = update.mean_rate
            gyro_nis[i] = update.nis
        if np.isfinite(star[0]):
            tracked = filtering.update(
                state,
                StarTracker(
                    attitude=tuple(star),
                    covariance=np.eye(3) * replay._Aiding.star_std**2,
                ),
            )
            state = tracked.state
            star_nis[i] = tracked.nis
        attitude[i] = state.attitude
        angle_covariance[i] = state.covariance[6:9, 6:9]
        if law is not None:
            rate[i] = [state.parameters[k] for k in _RATE_KEYS]
            rate_covariance[i] = state.covariance[15:18, 15:18]
    with (trial.directory / f"{trial.predictor}.npz").open("xb") as output:
        np.savez_compressed(
            output,
            allow_pickle=False,
            attitude_wxyz=attitude,
            angle_covariance=angle_covariance,
            interval_rate=interval_rate,
            rate=rate,
            rate_covariance=rate_covariance,
            star_nis=star_nis,
            gyro_nis=gyro_nis,
            acceleration_density=trial.acceleration_density,
            jerk_density=trial.jerk_density,
        )


def compare(
    directory: Path,
    mission: Mission,
    *,
    workers: int = 1,
    schedule: Aiding = Aiding.STANDARD,
    acceleration_density: float = 1e-5,
    jerk_density: float = 0.0001,
) -> None:
    """Replay one shared stream using all four predictors with fixed noise densities."""
    directory.mkdir(parents=True, exist_ok=False)
    capture(directory / "sensors.npz", mission, schedule=schedule)
    trials = [
        _Trial(
            directory=directory,
            predictor=k,
            acceleration_density=acceleration_density,
            jerk_density=jerk_density,
        )
        for k in Predictor
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(_fly, trials):
            pass


def _main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=81889)
    parser.add_argument("--profile", default="hg1700ag58")
    parser.add_argument("--hz", type=int, default=10)
    parser.add_argument(
        "--star-min-altitude-m", type=float, default=Mission().star_min_altitude_m
    )
    parser.add_argument(
        "--aiding",
        type=Aiding,
        choices=[Aiding.STANDARD, Aiding.TRACKER_GAP],
        default=Aiding.STANDARD,
    )
    args = parser.parse_args()
    mission = Mission(
        seed=args.seed,
        profile=args.profile,
        hz=args.hz,
        powered=True,
        lifting=True,
        inflation_s=5.0,
        canopy_stress=flight.CanopyStress.COMBINED,
        star_min_altitude_m=args.star_min_altitude_m,
    )
    compare(args.directory, mission, workers=args.workers, schedule=args.aiding)


if __name__ == "__main__":
    _main()
