"""Compare gyro-driven and latent body-rate filters on a shared powered flight."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from enum import StrEnum
from pathlib import Path
from shutil import copyfile

import numpy as np
from imu_error_model import load_example_profile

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

    def law(
        self, *, acceleration_density: float = 1e-5, jerk_density: float = 1e-4
    ) -> AngularModel | None:
        """Build the angular process, or use direct gyro control."""
        if self == Predictor.GYRO:
            return None
        if self == Predictor.ACCEL:
            return ConstantAngularAcceleration(spectral_density=jerk_density)
        if self == Predictor.RIGID:
            return RigidBody(
                inertia=(620.0, 850.0, 740.0),
                spectral_density=acceleration_density,
            )
        return ConstantRate(spectral_density=acceleration_density)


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


class _Strapdown(eskf.SpecificForce):
    """Propagate inertial navigation while the angular law owns extra states."""

    @staticmethod
    def _navigation(state: eskf.Nominal) -> eskf.Nominal:
        return eskf.Nominal(
            position=state.position,
            velocity=state.velocity,
            attitude=state.attitude,
            accel_bias=state.accel_bias,
            gyro_bias=state.gyro_bias,
        )

    def acceleration(self, state: eskf.Nominal) -> hamilton.Vector:
        return super().acceleration(self._navigation(state))

    def __call__(self, state: eskf.Nominal, dt: float) -> eskf.TranslationStep:
        if not state.parameters:
            return super().__call__(state, dt)
        step = super().__call__(self._navigation(state), dt)
        j = np.eye(state.dimension)[np.r_[0:6, 15 : state.dimension]]
        j[:6, :15] = step.jacobian
        return eskf.TranslationStep(
            position=step.position,
            velocity=step.velocity,
            parameters=state.parameters,
            noise=np.pad(step.noise, (0, len(state.parameters)))
            if step.noise is not None and self.accel_std
            else None,
            jacobian=j,
        )


_FIXED = _Stationary()
_RATE_KEYS = ("omega_x", "omega_y", "omega_z")
_SENSOR_AXES = [3, 4, 5, 9, 10, 11]


def capture(
    path: Path,
    mission: Mission,
    *,
    schedule: Aiding = Aiding.STANDARD,
    coupled: bool = False,
    until_s: float | None = None,
) -> None:
    """Write the shared sensor stream and independent scoring truth in SI units."""
    if until_s is not None and (not np.isfinite(until_s) or until_s < 1 / mission.hz):
        raise ValueError("capture must include at least one interval")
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
    forces: list[np.ndarray] = []
    pv: list[np.ndarray] = []
    gps: list[np.ndarray] = []
    for s in replay.samples(mission):
        if until_s is not None and s.seconds > until_s:
            break
        assert s.body_rate is not None
        seconds.append(s.seconds)
        steps.append(s.dt)
        phase.append(s.phase.value)
        altitude.append(float(np.linalg.norm(s.position) - flight._R))
        angles.append(hamilton.from_xyzw(s.attitude.as_quat()))
        rates.append(s.body_rate)
        gyros.append(s.gyro)
        if coupled:
            forces.append(s.force)
            pv.append(np.concatenate([s.position, s.velocity]))
            fix = aiding.fix(s)
            gps.append(
                np.concatenate([fix.position, fix.velocity])
                if fix
                else np.full(6, np.nan)
            )
        star = aiding.star(s)
        stars.append(star if star is not None else (np.nan, np.nan, np.nan, np.nan))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as output:
        np.savez_compressed(
            output,
            allow_pickle=False,
            coupled=coupled,
            force=forces,
            truth_pv=pv,
            gps=gps,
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
            vehicle=mission.vehicle_json(),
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
    correct_gain: bool = False


def _control(
    state: eskf.State,
    gyro: np.ndarray,
    dt: float,
    noise: np.ndarray,
    model: eskf.MotionModel,
) -> eskf.State:
    step = eskf.motion_dynamics(
        state,
        translation=model(state, dt),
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


def _scale(profile: str, correct_gain: bool) -> np.ndarray:
    """Map raw accelerometer and gyro signals and their additive biases to SI."""
    if not correct_gain:
        return np.ones(6)
    config = load_example_profile(profile).config
    gains = np.concatenate(
        [
            np.broadcast_to(channel.scale_factor, (3,))
            for channel in (config.accelerometer, config.gyroscope)
        ]
    )
    if not np.all(np.isfinite(gains)) or np.any(gains <= -1):
        raise ValueError("gain correction requires finite positive channel gains")
    return 1.0 / (1.0 + gains)


def _fly(
    trial: _Trial,
    *,
    initial: eskf.State | None = None,
    use_gps: bool = True,
    source: Path | None = None,
) -> None:
    with np.load(source or trial.directory / "sensors.npz", allow_pickle=False) as data:
        profile = str(data["profile"])
        state = (
            initial if initial is not None else replay._initial_state(int(data["seed"]))
        )
        steps = data["dt"]
        gyros = data["gyro"]
        stars = data["star_wxyz"]
        coupled = bool(data["coupled"])
        forces = data["force"]
        gps = data["gps"]
        prior = statistics(profile, 1 / int(data["hz"])).initial_bias
    scale = _scale(profile, trial.correct_gain)
    if trial.correct_gain:
        gyros = gyros * scale[3:]
        if coupled:
            forces = forces * scale[:3]
        prior = prior * np.outer(scale, scale)
    transform = np.outer(np.tile(scale, 2), np.tile(scale, 2))
    p = state.covariance.copy()
    p[12:15, 12:15] = prior[3:, 3:]
    if coupled:
        p[9:15, 9:15] = prior
    state = replace(state, covariance=p)
    law = trial.predictor.law(
        acceleration_density=trial.acceleration_density, jerk_density=trial.jerk_density
    )
    n = len(steps)
    rows = n if coupled else 0
    pv = np.empty((rows, 6))
    pv_cov = np.empty((rows, 6, 6))
    star_delta = np.full((rows, 6), np.nan)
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
    # Periodic common priors for paired short-window method benchmarks.
    stride = 100
    checkpoints: list[np.ndarray] = []
    priors: list[np.ndarray] = []
    for i, (dt, gyro, star) in enumerate(zip(steps, gyros, stars, strict=True)):
        if coupled and law is None and i % stride == 0:
            checkpoints.append(
                np.concatenate(
                    [
                        state.position,
                        state.velocity,
                        state.attitude,
                        state.accel_bias,
                        state.gyro_bias,
                    ]
                )
            )
            priors.append(state.covariance)
        joint = statistics(profile, round(float(dt), 12)).joint
        if trial.correct_gain:
            joint = joint * transform
        noise = joint[np.ix_(_SENSOR_AXES, _SENSOR_AXES)]
        model: eskf.MotionModel = _FIXED
        if coupled:
            mid = np.asarray(state.position) + 0.5 * dt * np.asarray(state.velocity)
            model = _Strapdown(
                accel=tuple(forces[i]),
                gravity=tuple(replay._gravity(mid)),
                accel_std=0.0,
            )
            rotation = np.asarray(hamilton.to_rotation_matrix(state.attitude))
        if law is None:
            interval_rate[i] = gyro - state.gyro_bias
            state = _control(state, gyro, dt, noise, model)
        else:
            update = law.predict_increment(
                state,
                model=model,
                dt=dt,
                delta_angle=tuple(dt * gyro),
                gyro_noise=noise,
            )
            state = update.state
            interval_rate[i] = update.mean_rate
            gyro_nis[i] = update.nis
        if coupled:
            # Independent of the gyro increment. Retain the profile's shared
            # delta-velocity and accelerometer bias innovations in starting axes.
            gain = np.zeros((state.dimension, 12))
            gain[:3, :3] = -0.5 * dt * rotation
            gain[3:6, :3] = -rotation
            gain[9:12, 6:9] = np.eye(3)
            state = eskf.with_covariance(
                state, state.covariance + gain @ joint @ gain.T
            )
            if use_gps and np.isfinite(gps[i, 0]):
                state = eskf.observe_position(state, gps[i, :3], std=3.0)
                state = eskf.observe_velocity(state, gps[i, 3:], std=0.15)
        if np.isfinite(star[0]):
            tracked = filtering.update(
                state,
                StarTracker(
                    attitude=tuple(star),
                    covariance=np.eye(3) * replay._Aiding.star_std**2,
                ),
            )
            if coupled:
                star_delta[i] = np.concatenate(
                    [tracked.state.position, tracked.state.velocity]
                ) - np.concatenate([state.position, state.velocity])
            state = tracked.state
            star_nis[i] = tracked.nis
        if coupled:
            pv[i] = np.concatenate([state.position, state.velocity])
            pv_cov[i] = state.covariance[:6, :6]
            np.linalg.cholesky(state.covariance)
        attitude[i] = state.attitude
        angle_covariance[i] = state.covariance[6:9, 6:9]
        if law is not None:
            rate[i] = [state.parameters[k] for k in _RATE_KEYS]
            rate_covariance[i] = state.covariance[15:18, 15:18]
    with (trial.directory / f"{trial.predictor}.npz").open("xb") as output:
        np.savez_compressed(
            output,
            allow_pickle=False,
            correct_gain=trial.correct_gain,
            checkpoint_stride=stride,
            checkpoint_state=checkpoints,
            checkpoint_covariance=priors,
            pv=pv,
            pv_covariance=pv_cov,
            star_delta_pv=star_delta,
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
    mission: Mission | Path,
    *,
    workers: int = 1,
    correct_gain: bool = False,
    coupled: bool = False,
    schedule: Aiding = Aiding.STANDARD,
    acceleration_density: float = 1e-5,
    jerk_density: float = 0.0001,
) -> None:
    """Use a mission or a saved sensors.npz with its original aiding and coupling."""
    if isinstance(mission, Path):
        if coupled or schedule != Aiding.STANDARD:
            raise ValueError("a saved stream determines coupling and aiding")
        with np.load(mission, allow_pickle=False) as source:
            if "coupled" not in source:
                raise ValueError("expected a rotation capture with a coupling flag")
    directory.mkdir(parents=True, exist_ok=False)
    if isinstance(mission, Path):
        copyfile(mission, directory / "sensors.npz")
    else:
        capture(directory / "sensors.npz", mission, schedule=schedule, coupled=coupled)
    trials = [
        _Trial(
            directory=directory,
            predictor=k,
            acceleration_density=acceleration_density,
            jerk_density=jerk_density,
            correct_gain=correct_gain,
        )
        for k in Predictor
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for _ in pool.map(_fly, trials):
            pass


def _main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--coupled",
        action="store_true",
        help="Propagate position and velocity with accelerometer and GPS updates",
    )
    parser.add_argument(
        "--correct-gain",
        action="store_true",
        help="Remove the known nominal IMU profile gains before filtering",
    )
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--from-capture",
        type=Path,
        help="Reuse a sensors.npz archive with its original sensor settings",
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--profile")
    parser.add_argument("--hz", type=int)
    parser.add_argument("--star-min-altitude-m", type=float)
    parser.add_argument(
        "--aiding",
        type=Aiding,
        choices=[Aiding.STANDARD, Aiding.TRACKER_GAP],
    )
    args = parser.parse_args()
    if args.from_capture is not None:
        if args.coupled or any(
            value is not None
            for value in (
                args.seed,
                args.profile,
                args.hz,
                args.star_min_altitude_m,
                args.aiding,
            )
        ):
            parser.error(
                "--from-capture already supplies the sensor and scenario settings"
            )
        compare(
            args.directory,
            args.from_capture,
            workers=args.workers,
            correct_gain=args.correct_gain,
        )
        return
    defaults = Mission(seed=81889)
    mission = Mission(
        seed=args.seed if args.seed is not None else defaults.seed,
        profile=args.profile if args.profile is not None else defaults.profile,
        hz=args.hz if args.hz is not None else defaults.hz,
        powered=True,
        lifting=True,
        inflation_s=5.0,
        canopy_stress=flight.CanopyStress.COMBINED,
        star_min_altitude_m=args.star_min_altitude_m
        if args.star_min_altitude_m is not None
        else defaults.star_min_altitude_m,
    )
    compare(
        args.directory,
        mission,
        workers=args.workers,
        correct_gain=args.correct_gain,
        coupled=args.coupled,
        schedule=args.aiding or Aiding.STANDARD,
    )


if __name__ == "__main__":
    _main()
