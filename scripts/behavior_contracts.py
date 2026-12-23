"""Expand the versioned behavior registry without importing QuatOps."""

from __future__ import annotations

import sys
from collections.abc import Collection, Iterable, Iterator, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, TypedDict

from scripts import REGISTRY
from scripts.core_catalog import load_catalog, matrix, write_csv

if TYPE_CHECKING:
    from pytest import TestReport

# The JSON input is heterogeneous. Validation below produces flat string
# rows so CSV exports and pytest node IDs use the same representation.
Registry = Mapping[str, Any]


@dataclass(frozen=True)
class Requirement:
    identifier: str
    spec: Mapping[str, Any]
    parameter: str


class Case(TypedDict):
    requirement: str
    variant: str
    route: str
    kernels: str
    batch_size: str
    expectation: str
    contract: str
    limitation: str
    operation: str
    module: str
    mode: str
    representation: str
    convention: str
    order: str
    axis: str
    limit: str
    nodeid: str


_Status = Literal["passed", "failed", "skipped", "gap"]


class CaseResult(Case):
    status: _Status


def requirements(registry: Registry) -> Iterator[Requirement]:
    """Yield the requirement ID, its specification and the pytest parameter.

    Individual checks use a variant as their parameter. Group and dispatch
    tests share one function across operations and need the full ID.
    """
    seen = set(registry["requirements"])
    for key, spec in registry["requirements"].items():
        yield Requirement(identifier=key, spec=spec, parameter=key.partition(".")[2])
    for group_id, group in registry.get("groups", {}).items():
        # Optional family prefixes let suites share variant names without
        # changing public operation.variant IDs.
        variant = group_id.split(".", 1)[-1]
        operations = group["operations"]
        spec = {key: value for key, value in group.items() if key != "operations"}
        if not operations:
            raise ValueError(f"Empty operation group: {variant}")
        for operation in operations:
            key = f"{operation}.{variant}"
            if key in seen:
                raise ValueError(f"Duplicate requirement: {key}")
            seen.add(key)
            yield Requirement(identifier=key, spec=spec, parameter=key)

    # Generate a retry case only for workloads with an acceleration path.
    # A layout-specific probe may still be NumPy-only for one order.
    for key, probe in registry["dispatch"].items():
        if (
            set(probe) - {"on_failure"} != {"batch_size", "kernels"}
            or type(probe["batch_size"]) is not int
            or probe["batch_size"] < 2
        ):
            raise ValueError(f"Invalid dispatch probe: {key}")
        kernels = probe["kernels"]
        if isinstance(kernels, dict):
            if set(kernels) != {"wxyz", "xyzw"}:
                raise ValueError(f"Missing dispatch order: {key}")
            orders: Collection[list[str]] = kernels.values()
        else:
            orders = [kernels]
        extra = probe.get("on_failure", [])
        if not isinstance(extra, list) or (extra and not all(orders)):
            raise ValueError(f"Invalid failure kernels: {key}")
        for names in orders:
            if (
                not isinstance(names, list)
                or not all(
                    isinstance(k, str) and k.isidentifier() for k in names + extra
                )
                or len(set(names + extra)) != len(names + extra)
            ):
                raise ValueError(f"Invalid kernels: {key}")
        for failure in (False, True):
            if failure and not any(orders):
                continue
            requirement = key + "_failure" if failure else key
            if requirement in seen:
                raise ValueError(f"Duplicate requirement: {requirement}")
            seen.add(requirement)
            yield Requirement(
                identifier=requirement,
                spec={
                    "mode": "vectorized",
                    "route": "fallback" if failure else "numpy",
                    "expectation": "Disable failed kernels and preserve results on retry"
                    if failure
                    else "Check dispatch and match acceleration-disabled results",
                    "test": "tests/test_dispatch_contracts.py::test_dispatch",
                    "batch_size": probe["batch_size"],
                    "kernels": kernels,
                    "on_failure": extra if failure else [],
                },
                parameter=requirement,
            )


def cases(catalog: Registry, registry: Registry) -> Iterator[Case]:
    """Expand each requirement into one case per applicable canonical backend.

    Consume the iterator fully to validate the final coverage of reviewed
    operations. Compatibility aliases are checked by the operation catalog.
    """
    reviewed = registry["reviewed"]
    supported = [row for row in matrix(catalog) if row["path"] == "canonical"]
    covered = set()
    for item in requirements(registry):
        requirement, spec, parameter = item.identifier, item.spec, item.parameter
        op, _, variant = requirement.partition(".")
        if op not in reviewed or not variant.isidentifier():
            raise ValueError(f"Invalid requirement {requirement}")
        fields = {"mode", "route", "expectation", "test"}
        if variant.startswith("dispatch"):
            fields.update({"batch_size", "kernels", "on_failure"})
        if set(spec) != fields:
            raise ValueError(f"Invalid fields for {requirement}")
        if spec["route"] not in ("default", "numpy", "numba", "fallback"):
            raise ValueError(f"Unknown route for {requirement}")
        if spec["route"] != "default" and spec["mode"] != "vectorized":
            raise ValueError(f"Expected vectorized mode for {requirement}")
        if not spec["expectation"].strip():
            raise ValueError(f"Missing expectation for {requirement}")
        matched = False
        for row in supported:
            if row["operation"] != op or spec["mode"] not in ("all", row["mode"]):
                continue
            route = spec["route"]
            expectation = spec["expectation"]
            kernels = spec.get("kernels", [])
            if isinstance(kernels, dict):
                kernels = kernels[row["order"]]
            if "kernels" in spec:
                kernels = kernels + spec["on_failure"]
                if route == "fallback" and not kernels:
                    continue
                if kernels and route != "fallback":
                    route = "numba"
                expectation += f" at batch size {spec['batch_size']} ({', '.join(kernels) or 'NumPy only'})"
            matched = True
            module = row["module"]
            covered.add((op, module))
            yield {
                "requirement": requirement,
                "variant": variant,
                "route": route,
                "kernels": " ".join(kernels),
                "batch_size": str(spec.get("batch_size", "")),
                "expectation": expectation,
                "contract": reviewed[op]["contract"],
                "limitation": reviewed[op].get("limitation", ""),
                "operation": row["operation"],
                "module": row["module"],
                "mode": row["mode"],
                "representation": row["representation"],
                "convention": row["convention"],
                "order": row["order"],
                "axis": row["axis"],
                "limit": row["limit"],
                "nodeid": f"{spec['test']}[{module}-{parameter}]",
            }
        if not matched:
            raise ValueError(f"No applicable backends for {requirement}")
    required = {
        (r["operation"], r["module"]) for r in supported if r["operation"] in reviewed
    }
    if (
        not reviewed
        or not set(reviewed) <= catalog["operations"].keys()
        or required != covered
    ):
        raise ValueError("Review includes unknown operations or uncovered backends")


def results(
    expected: Iterable[Case],
    reports: Mapping[str, Mapping[str, TestReport]],
) -> Iterator[CaseResult]:
    """A passing test without its designated assertion is a coverage gap."""
    for case in expected:
        phases = reports.get(case["nodeid"], {})
        status: _Status = "gap"
        if any(report.failed for report in phases.values()):
            status = "failed"
        elif any(
            report.skipped or hasattr(report, "wasxfail") for report in phases.values()
        ):
            status = "skipped"
        elif set(phases) == {"setup", "call", "teardown"}:
            # A node ID alone cannot prove the expected backend was exercised.
            marker = ("verified_contract", (case["requirement"], case["module"]))
            if marker in phases["call"].user_properties:
                status = "passed"
        yield {**case, "status": status}


if __name__ == "__main__":
    write_csv(sys.stdout, list(cases(load_catalog(), load_catalog(REGISTRY))))
