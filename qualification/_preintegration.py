"""First-order right-error covariance for a block of start-frame IMU increments."""

from dataclasses import dataclass, field
from functools import lru_cache

import numpy as np
from imu_error_model import characterize_imu_error_process, load_example_profile

from quatops.python import hamilton


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Statistics:
    initial_bias: np.ndarray
    joint: np.ndarray


@lru_cache(maxsize=64)
def statistics(profile: str, dt: float) -> Statistics:
    """Project persistent innovations onto the two additive bias states in SI units."""
    cfg = load_example_profile(profile).config
    estimate = characterize_imu_error_process(
        cfg, dt=dt, include_quantization_approximation=True
    )
    initial = np.zeros((6, 6))
    # Noise in measured delta-v, measured delta-angle and the two bias increments.
    joint = np.zeros((12, 12))
    for i, channel in enumerate((estimate.accelerometer, estimate.gyroscope)):
        a = slice(3 * i, 3 * i + 3)
        b = slice(6 + 3 * i, 9 + 3 * i)
        p = channel.persistent
        initial[a, a] = p.initial_bias_covariance
        joint[a, a] = channel.conditional_increment_covariance / channel.output_scale**2
        joint[a, b] = (
            channel.increment_state_process_cross_covariance
            @ p.measurement_matrix.T
            / channel.output_scale
        )
        joint[b, a] = joint[a, b].T
        joint[b, b] = (
            p.measurement_matrix @ p.process_covariance @ p.measurement_matrix.T
        )
    initial.flags.writeable = joint.flags.writeable = False
    return Statistics(initial_bias=initial, joint=joint)


@dataclass(slots=True, kw_only=True, eq=False)
class Integration:
    """Position and velocity in starting axes, local angle and body biases."""

    profile: str
    covariance: np.ndarray = field(default_factory=lambda: np.zeros((15, 15)))
    transition: np.ndarray = field(default_factory=lambda: np.eye(15))
    displacement: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def add(
        self,
        *,
        rotation: hamilton.Quaternion,
        impulse: np.ndarray,
        force: np.ndarray,
        angle: np.ndarray,
        dt: float,
    ) -> None:
        # The accelerometer increment precedes the rotation into the next axes.
        r = np.asarray(hamilton.to_rotation_matrix(rotation))
        self.displacement += dt * impulse + 0.5 * dt**2 * (r @ force)
        j = np.asarray(hamilton.so3_right_jacobian(angle))
        f = np.eye(15)
        f[:3, 3:6] = np.eye(3) * dt
        f[3:6, 6:9] = -dt * r @ hamilton.skew_matrix(force)
        f[3:6, 9:12] = -dt * r
        f[:3, 6:12] = 0.5 * dt * f[3:6, 6:12]
        f[6:9, 6:9] = np.asarray(
            hamilton.to_rotation_matrix(hamilton.from_rotvec(angle))
        ).T
        f[6:9, 12:15] = -dt * j
        # True minus estimated. Increment noise enters with opposite sign
        # to the persistent state innovation that produced part of it.
        g = np.zeros((15, 12))
        g[:3, :3] = -0.5 * dt * r
        g[3:6, :3] = -r
        g[6:9, 3:6] = -j
        g[9:, 6:] = np.eye(6)
        q = statistics(self.profile, round(dt, 12)).joint
        self.transition = f @ self.transition
        self.covariance = f @ self.covariance @ f.T + g @ q @ g.T

    def world_noise(self, attitude: hamilton.Quaternion) -> np.ndarray:
        transform = np.eye(15)
        transform[:3, :3] = transform[3:6, 3:6] = hamilton.to_rotation_matrix(attitude)
        return transform @ self.covariance @ transform.T

    def observation(
        self, rotation: hamilton.Quaternion, impulse: np.ndarray, dt: float
    ) -> np.ndarray:
        """Map block errors into a specific-force reading in final body axes."""
        end = np.asarray(hamilton.to_rotation_matrix(rotation)).T
        h = np.zeros((3, 15))
        h[:, 3:6] = -end / dt
        h[:, 6:9] = -np.asarray(hamilton.skew_matrix(end @ impulse / dt))
        h[:, 9:12] = -np.eye(3)
        return h
