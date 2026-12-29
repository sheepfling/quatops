"""Common validation at optional configuration boundaries."""

from pydantic import BaseModel, ConfigDict


class Config(BaseModel, frozen=True):
    model_config = ConfigDict(
        extra="forbid",
        validate_default=True,
        allow_inf_nan=False,
        strict=True,
    )
