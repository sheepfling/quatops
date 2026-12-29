"""Consumer workflows from serialized configuration to native prediction."""

import numpy as np
import pytest
from pydantic import ValidationError

from quatops_estimation.eskf import State
from quatops_estimation.imm import Bank, Mode
from quatops_estimation.motion import KinematicBicycle
from quatops_estimation.navigation_config import Bicycle, NavigationConfig, SensorConfig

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


def test_sensor_document_with_custom_bank() -> None:
    sensor = SensorConfig.model_validate_json(
        '{"gyro_density":0.002,"position_std":0.5,"lever_arm":[1.0,2.0,0.0]}'
    )
    mode = Mode(
        name="road",
        probability=1.0,
        state=_PRIOR,
        model=KinematicBicycle(wheelbase=2.5, speed=1.0, steering=0.0),
    )
    bank = Bank(modes=(mode,))
    setup = sensor.initialize(bank)
    assert setup.bank is bank
    assert setup.control(_ZERO, dt=0.25).gyro_std == 0.004
    gps = setup.gps(_PRIOR.position)
    np.testing.assert_array_equal(gps.residual(_PRIOR), [-1, -2, 0])
    np.testing.assert_array_equal(gps.covariance, 0.25 * np.eye(3))
    with pytest.raises(ValueError, match="not configured"):
        setup.velocity(_ZERO)


_ROLLING = '{"kind":"bicycle","controls":{"wheelbase":2.7,"speed":8.0,"steering":0.1}}'


def test_bicycle_document_preserves_the_native_model() -> None:
    config = NavigationConfig.model_validate_json(
        _DOCUMENT.replace('{"kind":"coast"}', _ROLLING)
    )
    assert NavigationConfig.model_validate_json(config.model_dump_json()) == config
    motion = config.modes[0].motion
    assert isinstance(motion, Bicycle)
    assert isinstance(motion.controls, KinematicBicycle)
    assert config.initialize(_PRIOR).bank.modes[0].model is motion.controls
    assert motion.controls.speed_std == 0.0


@pytest.mark.parametrize(
    "invalid",
    [
        _ROLLING.replace("2.7", "0.0"),
        _ROLLING.replace("8.0", '"8.0"'),
        _ROLLING.replace("0.1", "1.8"),
        _ROLLING.replace("0.1", '0.1,"unknown":1'),
        _ROLLING.replace("0.1", '0.1,"speed_std":-0.5'),
    ],
)
def test_bicycle_rejects_invalid_controls(invalid: str) -> None:
    with pytest.raises(ValidationError):
        Bicycle.model_validate_json(invalid)
