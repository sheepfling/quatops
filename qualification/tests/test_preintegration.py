"""Independent discrete replay of the joint inertial error and force reading."""

import numpy as np
from scipy.linalg import block_diag
from scipy.spatial.transform import Rotation

from qualification._preintegration import Integration, statistics
from qualification.friendship_imu import Mission
from quatops.python import hamilton


def test_joint_covariance_by_perturbing_each_increment() -> None:
    intervals = [0.1, 0.1, 0.037]
    angles = np.array([[0.2, -0.3, 0.1], [-0.1, 0.1, 0.4], [0.2, 0, 0]])
    forces = np.array([[2.0, -1.0, 8.0], [4.0, 0.0, 5.0], [0.0, 5.0, 2.0]])
    block = Integration(profile=Mission().profile)
    attitude = Rotation.identity()
    velocity = np.zeros(3)
    for dt, angle, force in zip(intervals, angles, forces, strict=True):
        block.add(
            rotation=hamilton.from_xyzw(attitude.as_quat()),
            impulse=velocity,
            force=force,
            angle=angle,
            dt=dt,
        )
        velocity += attitude.apply(force) * dt
        attitude = attitude * Rotation.from_rotvec(angle)

    def replay(errors: np.ndarray) -> np.ndarray:
        r = Rotation.identity()
        p = np.zeros(3)
        v = np.zeros(3)
        bias = np.zeros(6)
        for i, dt in enumerate(intervals):
            noise = errors[12 * i : 12 * i + 12]
            dv = r.apply((forces[i] + bias[:3]) * dt + noise[:3])
            p += dt * (v + 0.5 * dv)
            v += dv
            r = r * Rotation.from_rotvec(angles[i] + bias[3:] * dt + noise[3:6])
            bias += noise[6:]
        reading = r.inv().apply(v) / sum(intervals) - bias[:3]
        return np.concatenate([-p, -v, (r.inv() * attitude).as_rotvec(), bias, reading])

    baseline = replay(np.zeros(36))
    np.testing.assert_allclose(-baseline[:3], block.displacement)
    eps = 1e-5
    sensitivity = np.column_stack(
        [(replay(d) - replay(-d)) / (2 * eps) for d in eps * np.eye(36)]
    )
    noise = block_diag(*(statistics(block.profile, t).joint for t in intervals))
    expected = sensitivity @ noise @ sensitivity.T
    projection = block.observation(
        hamilton.from_xyzw(attitude.as_quat()), velocity, sum(intervals)
    )
    joint = np.vstack([np.eye(15), projection])
    actual = joint @ block.covariance @ joint.T
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-20)
    assert np.linalg.norm(actual[6:9, 15:]) > 0
    assert np.linalg.eigvalsh(block.covariance)[0] > 0


def test_profile_units_and_bias_timing() -> None:
    # HG1700AG58 in imu-error-model 0.1.4. The new bias affects this
    # interval's increment, and startup uncertainty belongs only in P0.
    stats = statistics("hg1700ag58", 0.1)
    np.testing.assert_allclose(
        stats.initial_bias.diagonal(),
        np.repeat([1.92341e-4, 4.70089e-11], 3),
        rtol=1e-5,
    )
    np.testing.assert_allclose(
        stats.joint.diagonal()[:6], np.repeat([1.18802e-8, 1.32213e-10], 3), rtol=1e-5
    )
    np.testing.assert_allclose(stats.joint[:6, 6:], 0.1 * stats.joint[6:, 6:])
    assert not stats.joint.flags.writeable
