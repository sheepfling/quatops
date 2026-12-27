"""Load a named two-mode IMM, then track synthetic braking using native records."""

from pathlib import Path

import numpy as np

from quatops_estimation.eskf import State
from quatops_estimation.navigation_config import NavigationConfig


def _main() -> None:
    document = Path(__file__).with_suffix(".json").read_bytes()
    config = NavigationConfig.model_validate_json(document)
    zero = (0.0, 0.0, 0.0)
    prior = State(
        position=zero,
        velocity=(20.0, 0.0, 0.0),
        attitude=(1.0, 0.0, 0.0, 0.0),
        accel_bias=zero,
        gyro_bias=zero,
        covariance=np.diag([1.0] * 3 + [0.01] * 3 + [1e-5] * 9),
    )
    setup = config.initialize(prior)
    bank = setup.bank
    dt = 0.1
    control = setup.control(zero, dt=dt)
    for step in range(1, 11):
        t = step * dt
        bank = bank.advance(control, dt=dt)
        bank = bank.update(setup.gps((100 * np.log1p(0.2 * t), 0.0, 0.0)))
        bank = bank.update(setup.velocity((20 / (1 + 0.2 * t), 0.0, 0.0)))
        bank = bank.update(setup.star(prior.attitude))
    print(f"{bank.dominant.name} probability {bank.dominant.probability:.3f}")
    print(f"Forward speed {bank.estimate().velocity[0]:.3f} m/s")
    assert bank.dominant.name == "braking"
    assert abs(bank.estimate().velocity[0] - 20 / 1.2) < 0.1


if __name__ == "__main__":
    _main()
