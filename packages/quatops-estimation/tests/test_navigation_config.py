"""Consumer workflows from serialized configuration to native prediction."""

import numpy as np
import pytest
from pydantic import ValidationError

from quatops_estimation.eskf import State
from quatops_estimation.navigation_config import NavigationConfig

_DOCUMENT = """{
  "modes": [
    {"name":"free", "probability":0.75, "motion":{"kind":"coast"}},
    {"name":"air", "probability":0.25, "motion":{"kind":"drag","coefficient":0.01},
     "driver":"CWCJ","acceleration_std":0.1,"spectral_density":0.002,"square_root":true}
  ],
  "switching":{"policy":{"kind":"dwell","rows":[
    {"name":"air","seconds":10,"destinations":[{"name":"free","probability":1}]},
    {"name":"free","seconds":40,"destinations":[{"name":"air","probability":1}]}
  ]}},
  "sensors":{"gyro_density":0.001,"position_std":1,"velocity_std":0.1,"attitude_std":0.02}
}"""
_ZERO = (0.0, 0.0, 0.0)
_PRIOR = State(
    position=(7e6, 0.0, 0.0),
    velocity=(1.0, 0.0, 0.0),
    attitude=(1.0, 0.0, 0.0, 0.0),
    accel_bias=_ZERO,
    gyro_bias=_ZERO,
    covariance=np.eye(15) * 1e-4,
)


def test_configuration_round_trip_and_run() -> None:
    config = NavigationConfig.model_validate_json(_DOCUMENT)
    assert config == NavigationConfig.model_validate_json(config.model_dump_json())
    assert NavigationConfig.model_json_schema()["additionalProperties"] is False
    setup = config.initialize(_PRIOR)
    control = setup.control(_ZERO, dt=0.25)
    assert control.gyro_std == 0.002
    bank = setup.bank.advance(control, dt=0.25)
    assert [m.state.dimension for m in bank.modes] == [15, 18]
    for reading in (
        setup.gps(_PRIOR.position),
        setup.velocity(_PRIOR.velocity),
        setup.star(_PRIOR.attitude),
    ):
        bank = bank.update(reading)
    assert bank.dominant.name == "free"
    assert np.linalg.eigvalsh(bank.estimate().covariance).min() > 0


def test_gravity_hybrid_and_missing_sensor() -> None:
    document = _DOCUMENT.replace(
        '{"kind":"coast"}', '{"kind":"gravity","mu":3.986e14},"algorithm":"hybrid"'
    )
    config = NavigationConfig.model_validate_json(
        document.replace(',"attitude_std":0.02', "")
    )
    setup = config.initialize(_PRIOR)
    assert (
        setup.bank.advance(setup.control(_ZERO, dt=0.1), dt=0.1).estimate().velocity[0]
        < 1.0
    )
    with pytest.raises(ValueError, match="not configured"):
        setup.star(_PRIOR.attitude)
    with pytest.raises(ValueError):
        config.initialize(_PRIOR.with_residual_acceleration(std=1.0))


@pytest.mark.parametrize(
    "document",
    [
        _DOCUMENT.replace('"free"', '"other"', 1),
        _DOCUMENT.replace("0.75", "0.7"),
        _DOCUMENT.replace('"coast"', '"unknown"'),
        _DOCUMENT.replace('"CWCJ"', '"CWCA"'),
        _DOCUMENT.replace('"gyro_density"', '"typo"'),
        _DOCUMENT.replace('"position_std":1', '"position_std":0'),
    ],
)
def test_invalid_config(document: str) -> None:
    with pytest.raises(ValidationError):
        NavigationConfig.model_validate_json(document)
