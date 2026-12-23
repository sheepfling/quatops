"""Typed semantic models for upstream engine-convention evidence."""

from __future__ import annotations

from datetime import date
from typing import Annotated, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field

Vector3 = tuple[float, float, float]
QuaternionXYZW = tuple[float, float, float, float]
RotationMatrix3 = tuple[Vector3, Vector3, Vector3]
EulerOrder = Literal["XYZ", "XZY", "YXZ", "YZX", "ZXY", "ZYX"]


class EngineEulerCase(BaseModel):
    """One published Euler-convention case and its expected rotations."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: Annotated[
        str, Field(description="Stable key for matching this example to its source.")
    ]
    engine: Annotated[
        str, Field(description="Name of the engine whose published example is checked.")
    ]
    evidence_kind: Annotated[
        Literal["upstream_static_fixture"],
        Field(description="Origin of this example, independent of a local runtime."),
    ]
    input_degrees_xyz: Annotated[
        Vector3,
        Field(description="Input angles in degrees, listed by axis before reordering."),
    ]
    api_input_unit: Annotated[
        Literal["radians"],
        Field(description="Unit used by the referenced Euler constructor."),
    ]
    engine_order: Annotated[
        EulerOrder,
        Field(
            description="Sequence in which the referenced convention applies the axes."
        ),
    ]
    intrinsic: Annotated[
        bool, Field(description="Whether the rotations use the moving axes.")
    ]
    expected_quaternion_xyzw: Annotated[
        QuaternionXYZW,
        Field(description="Published quaternion coefficients with the scalar last."),
    ]
    expected_matrix_rows: Annotated[
        RotationMatrix3,
        Field(description="Rows of the reference matrix for the same orientation."),
    ]
    quaternion_atol: Annotated[
        float,
        Field(description="Absolute tolerance for the quaternion coefficient check."),
    ]
    matrix_atol: Annotated[
        float, Field(description="Absolute tolerance for each reference matrix entry.")
    ]
    # Pydantic evaluates this annotation on Python 3.9, so keep typing syntax.
    upstream_quaternion_tolerance: Annotated[
        Optional[float],
        Field(description="Source tolerance, or null when the source gives none."),
    ]
    source_urls: Annotated[
        tuple[str, ...],
        Field(description="Published sources used to reconstruct this example."),
    ]


class EngineEulerEvidence(BaseModel):
    """Fixture metadata that distinguishes published data from runtime captures."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    schema_version: Annotated[
        Literal[1], Field(description="Version of the evidence format.")
    ]
    research_date: Annotated[
        date, Field(description="Date the reference data was reviewed.")
    ]
    evidence_kind: Annotated[
        Literal["upstream_static_fixtures_not_local_native_captures"],
        Field(description="Provenance shared by the examples in this document."),
    ]
    quaternion_order: Annotated[
        Literal["xyzw"],
        Field(description="Component order used by the reference quaternions."),
    ]
    matrix_layout: Annotated[
        str, Field(description="How to interpret the reference matrix entries.")
    ]
    input_note: Annotated[
        str,
        Field(description="How to translate source angles into the example inputs."),
    ]
    precision_note: Annotated[
        str, Field(description="Limits on the precision of the published values.")
    ]
    comparison_note: Annotated[
        str,
        Field(
            description="Rules for comparing the published and calculated rotations."
        ),
    ]
    native_engines_executed: Annotated[
        tuple[str, ...],
        Field(description="Native runtimes exercised while collecting this evidence."),
    ]
    unreal_expected_values: Annotated[
        None,
        Field(
            description="Reserved for native Unreal results, which are unavailable here."
        ),
    ]
    cases: Annotated[
        tuple[EngineEulerCase, ...],
        Field(description="Published examples to verify independently."),
    ]
