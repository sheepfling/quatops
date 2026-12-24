"""Map physical Hamilton wxyz fixtures to canonical public input and output layouts."""

from __future__ import annotations

from typing import Any

import numpy as np

from tests.oracle_support import NUMPY_MODULES, SCALAR_MODULES

CANONICAL = (
    tuple(
        m for m in SCALAR_MODULES if m.startswith(("quatops.python.", "quatops.types."))
    )
    + NUMPY_MODULES
)


def native(module: str, value: Any, kind: str) -> Any:
    """Use q for quaternion, v for vector, m for matrix and s for scalar axes."""
    data = np.asarray(value).view()
    if kind == "q":
        if "jpl" in module:
            data = data * [1, -1, -1, -1]
        if module.endswith(".xyzw") or (
            module not in NUMPY_MODULES and "jpl" in module
        ):
            data = np.roll(data, -1, axis=-1)
    if kind == "s" and not data.ndim:
        return data.item()
    if module not in NUMPY_MODULES:
        return data.tolist() if data.ndim else data.item()
    if ".components_first." in module:
        if kind == "m":
            data = np.moveaxis(data, (-2, -1), (0, 1))
        elif kind in ("q", "v"):
            data = np.moveaxis(data, -1, 0)
    data.flags.writeable = False
    return data
