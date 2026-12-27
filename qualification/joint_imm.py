"""Replay selected angular and translational pairs on the full coupled IMU stream."""

from argparse import ArgumentParser
from dataclasses import replace
from pathlib import Path

import numpy as np

from qualification import friendship as flight
from qualification._preintegration import statistics
from qualification.friendship_imu import _Aiding, _gravity
from qualification.rotation_flight import _scale, _Strapdown
from quatops_estimation import eskf
from quatops_estimation.angular import ConstantRate, RigidBody
from quatops_estimation.forces import CentralGravity, TranslationalDynamics
from quatops_estimation.imm import Bank, Mode

__all__ = ["run"]

_COAST = TranslationalDynamics(forces=[CentralGravity(mu=flight._MU)])
_RIGID = RigidBody(inertia=(620.0, 850.0, 740.0), spectral_density=1e-7)
_LAWS = {
    "imu/maneuver": ConstantRate(spectral_density=1e-4),
    "imu/rigid": _RIGID,
    "gravity/rigid": _RIGID,
}
_TRANSITION = np.array(
    [[0.99, 0.009, 0.001], [0.005, 0.99, 0.005], [0.001, 0.004, 0.995]]
)


def _enter(nav: eskf.State) -> eskf.State:
    return _LAWS["imu/maneuver"].initialize(
        nav, rate=(0.0, 0.0, 0.0), prior=0.01 * np.eye(3)
    )


def run(directory: Path, output: Path) -> None:
    """Run a three-pair bank with no phase input. Save normalized probabilities and errors."""
    with np.load(directory / "gyro.npz", allow_pickle=False) as ctrl:
        v = ctrl["checkpoint_state"][0]
        base = eskf.State(
            position=tuple(v[:3]),
            velocity=tuple(v[3:6]),
            attitude=tuple(v[6:10]),
            accel_bias=tuple(v[10:13]),
            gyro_bias=tuple(v[13:]),
            covariance=ctrl["checkpoint_covariance"][0],
        )
        corrected = bool(ctrl["correct_gain"])
    with np.load(directory / "sensors.npz", allow_pickle=False) as stream:
        profile = str(stream["profile"])
        seed = int(stream["seed"])
        scale = _scale(profile, corrected)
        force = stream["force"] * scale[:3]
        gyro = stream["gyro"] * scale[3:]
        gps = stream["gps"]
        star = stream["star_wxyz"]
        steps = stream["dt"]
        time = stream["seconds"]
        if int(stream["hz"]) != 10:
            raise ValueError("switch probabilities assume 10 Hz")
    state = _enter(base)
    bank = Bank(
        modes=tuple(
            Mode(
                name=name,
                model=_COAST,
                state=state,
                probability=1 / len(_LAWS),
                state_group="rates",
                enter=_enter,
            )
            for name in _LAWS
        )
    )
    prob = np.empty((len(time), len(_LAWS)))
    pv = np.empty((len(time), 6))
    attitude = np.empty((len(time), 4))
    cov = np.empty((len(time), 9, 9))
    axes = [3, 4, 5, 9, 10, 11]
    gains = np.tile(scale, 2)
    for i, dt in enumerate(steps):
        q = statistics(profile, round(float(dt), 12)).joint * np.outer(gains, gains)
        mid = np.asarray(base.position) + 0.5 * dt * np.asarray(base.velocity)
        model = _Strapdown(
            accel=tuple(force[i]),
            gravity=tuple(_gravity(mid)),
            accel_std=float(np.sqrt(q[0, 0]) / dt),
        )
        bank = replace(
            bank,
            modes=tuple(
                replace(m, model=model) if m.name.startswith("imu/") else m
                for m in bank.modes
            ),
        )
        bank = bank.predict_increment(
            rotation=lambda m: _LAWS[m.name],
            transition=_TRANSITION,
            dt=dt,
            delta_angle=tuple(dt * gyro[i]),
            gyro_noise=q[np.ix_(axes, axes)],
            accel_walk_std=float(np.sqrt(q[6, 6] / dt)),
        )
        if np.isfinite(gps[i, 0]):
            bank = bank.observe_position(gps[i, :3], std=3.0).observe_velocity(
                gps[i, 3:], std=0.15
            )
        if np.isfinite(star[i, 0]):
            bank = bank.observe_attitude(tuple(star[i]), std=_Aiding.star_std)
        base = bank.estimate()
        np.linalg.cholesky(base.covariance)
        prob[i] = [m.probability for m in bank.modes]
        pv[i] = [*base.position, *base.velocity]
        attitude[i] = base.attitude
        cov[i] = base.covariance[:9, :9]
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        seconds=time,
        profile=profile,
        seed=seed,
        correct_gain=corrected,
        probability=prob,
        names=list(_LAWS),
        pv=pv,
        attitude_wxyz=attitude,
        covariance=cov,
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.directory, args.output)
