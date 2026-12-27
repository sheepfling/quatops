"""Smoke-test installed wheels outside the checkout before adding test extras."""

import sys
from importlib.metadata import requires
from importlib.util import find_spec

from quatops.python import hamilton

if __name__ == "__main__":
    distribution = sys.argv[1]
    assert hamilton.__all__
    assert find_spec("qualification") is None
    for requirement in requires(distribution) or ():
        assert not requirement.lower().replace("_", "-").startswith("imu-error-model")
    if distribution == "quatops":
        assert find_spec("quatops_estimation") is None
        assert find_spec("numpy") is None
    else:
        assert find_spec("numpy") is not None
        from quatops_estimation import eskf, imm, mixture, switching

        assert "Bank" in imm.__all__ and "Bank" in mixture.__all__
        assert "FixedTransition" in switching.__all__
        assert "pydantic" not in sys.modules

        assert eskf.predict.__module__ == "quatops_estimation.eskf"
    for module in ("scipy", "numba", "imu_error_model"):
        assert find_spec(module) is None
