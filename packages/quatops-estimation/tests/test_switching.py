"""Configuration parsing, interval laws, and shared IMM contracts."""

from dataclasses import replace
from json import dumps, loads
from math import exp

import numpy as np
import pytest
from numpy.testing import assert_allclose
from pydantic import ValidationError

from quatops_estimation.switching import (
    ContinuousTimeMarkov,
    FixedTransition,
    ModeWeight,
    ScheduledTransition,
    Stage,
)
from quatops_estimation.switching_config import SwitchingConfig

_MODES = (
    ModeWeight(name="hold", probability=0.6),
    ModeWeight(name="turn", probability=0.4),
)
_DWELL = """{"policy":{"kind":"dwell","rows":[
{"name":"turn","seconds":2,"destinations":[{"name":"hold","probability":1}]},
{"name":"hold","seconds":4,"destinations":[{"name":"turn","probability":1}]}
]}}"""
_RATES = """{"policy":{"kind":"rates","rows":[
{"name":"hold","destinations":[{"name":"turn","per_second":0.25}]},
{"name":"turn","destinations":[{"name":"hold","per_second":0.5}]}
]}}"""
_FIXED = """{"policy":{"kind":"fixed","rows":[
{"name":"turn","destinations":[{"name":"hold","probability":1}]},
{"name":"hold","destinations":[{"name":"turn","probability":0.2},{"name":"hold","probability":0.8}]}
]}}"""


@pytest.mark.parametrize("document", [_DWELL, _RATES])
def test_elapsed_time_invariance(document: str) -> None:
    config = SwitchingConfig.model_validate_json(document)
    assert config.runtime is config.runtime
    assert isinstance(config.runtime, ContinuousTimeMarkov)
    restored = SwitchingConfig.model_validate_json(config.model_dump_json())
    assert config == restored
    assert set(restored.model_dump()) == {"policy"}
    law = restored.runtime
    p = law.matrix(_MODES, dt=2.0)
    assert_allclose(p[0, 1], (1 - exp(-1.5)) / 3)
    assert_allclose(p[1, 0], 2 * p[0, 1])
    for steps in (2, 20, 200):
        assert_allclose(
            np.linalg.matrix_power(law.matrix(_MODES, dt=2 / steps), steps),
            p,
            rtol=1e-12,
        )


def test_fixed_order_snapshot_and_schedule() -> None:
    fixed = SwitchingConfig.model_validate_json(_FIXED).runtime
    assert isinstance(fixed, FixedTransition)
    assert_allclose(fixed.matrix(_MODES, dt=2.0), [[0.8, 0.2], [1, 0]])
    with pytest.raises(ValueError):
        fixed.probabilities.flags.writeable = True
    with pytest.raises(ValueError, match="names"):
        fixed.matrix((_MODES[0], replace(_MODES[1], name="new")), dt=1)
    stages = [
        {"start": 0, "policy": loads(_FIXED)["policy"]},
        {"start": 2, "policy": loads(_RATES)["policy"]},
    ]
    scheduled = SwitchingConfig.model_validate_json(
        dumps({"policy": {"kind": "schedule", "stages": stages}})
    ).runtime
    assert isinstance(scheduled, ScheduledTransition)
    assert_allclose(scheduled.matrix(_MODES, start=1.0, dt=1.0), [[0.8, 0.2], [1, 0]])
    assert scheduled.matrix(_MODES, start=2.0, dt=1.0)[1, 0] < 1.0
    for start in (None, -1.0, 1.5):
        with pytest.raises(ValueError):
            scheduled.matrix(_MODES, start=start, dt=1.0)
    with pytest.raises(ValueError):
        ScheduledTransition(
            stages=(Stage(start=1.0, model=fixed), Stage(start=0.0, model=fixed))
        )


@pytest.mark.parametrize(
    "document",
    [
        _DWELL.replace('"seconds":2', '"seconds":0'),
        _DWELL.replace('"seconds":2', '"seconds":2,"typo":1'),
        _DWELL.replace('"seconds":2', '"seconds":"2"'),
        _DWELL.replace('"probability":1', '"probability":0.1'),
        _DWELL.replace('"turn"', '"hold"', 1),
        _RATES.replace("0.25", "-1"),
        _RATES.replace('"turn"', '"other"', 1),
        _RATES.replace('"turn"', '"hold"', 1),
        _FIXED.replace("0.8", "0.7"),
        _FIXED.replace('"probability":1', '"probability":true'),
        _FIXED.replace('"hold","probability":0.8', '"turn","probability":0.8'),
    ],
)
def test_invalid_graph(document: str) -> None:
    with pytest.raises(ValidationError):
        SwitchingConfig.model_validate_json(document)


def test_decimal_event_boundary() -> None:
    fixed = FixedTransition(names=("hold", "turn"), probabilities=np.eye(2))
    schedule = ScheduledTransition(
        stages=(Stage(start=0.0, model=fixed), Stage(start=0.3, model=fixed))
    )
    assert_allclose(schedule.matrix(_MODES, start=0.1, dt=0.2), np.eye(2))
    with pytest.raises(ValueError, match="split"):
        schedule.matrix(_MODES, start=0.1, dt=0.20001)


@pytest.mark.parametrize("deep", [False, True])
def test_policy_replacement_recompiles(deep: bool) -> None:
    old = SwitchingConfig.model_validate_json(_DWELL)
    original = old.runtime
    new = SwitchingConfig.model_validate_json(
        _DWELL.replace('"seconds":4', '"seconds":2')
    )
    updated = old.model_copy(update={"policy": new.policy}, deep=deep)
    assert updated == new
    assert updated.runtime is not original
    assert_allclose(
        updated.runtime.matrix(_MODES, dt=1), new.runtime.matrix(_MODES, dt=1)
    )
    assert old.runtime is original
    assert isinstance(original, ContinuousTimeMarkov) and isinstance(
        updated.runtime, ContinuousTimeMarkov
    )
    assert original.generator[1, 0] == 0.25
    assert updated.runtime.generator[1, 0] == 0.5
