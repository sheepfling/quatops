"""Expand the versioned behavior registry without importing QuatOps."""

import sys

from scripts.core_catalog import ROOT, load_catalog, matrix, write_csv

REGISTRY = ROOT / "docs" / "behavior_contracts.json"


def requirements(registry):
    """Expand shared variants while preserving the original pilot test IDs."""
    seen = set(registry["requirements"])
    for key, spec in registry["requirements"].items():
        yield key, spec, key.partition(".")[2]
    for group_id, group in registry.get("groups", {}).items():
        # Optional family prefixes let suites share variant names without
        # changing public operation.variant IDs.
        variant = group_id.split(".", 1)[-1]
        spec = group.copy()
        operations = spec.pop("operations")
        if not operations:
            raise ValueError(f"Empty operation group: {variant}")
        for operation in operations:
            key = f"{operation}.{variant}"
            if key in seen:
                raise ValueError(f"Duplicate requirement: {key}")
            seen.add(key)
            yield key, spec, key


def cases(catalog, registry):
    reviewed = registry["reviewed"]
    supported = [row for row in matrix(catalog) if row["path"] == "canonical"]
    covered = set()
    for requirement, spec, parameter in requirements(registry):
        op, _, variant = requirement.partition(".")
        if op not in reviewed or not variant.isidentifier():
            raise ValueError(f"Invalid requirement {requirement}")
        if set(spec) != {"mode", "route", "expectation", "test"}:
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
            matched = True
            module = row["module"]
            covered.add((op, module))
            yield {
                "requirement": requirement,
                "variant": variant,
                "route": spec["route"],
                "expectation": spec["expectation"],
                "contract": reviewed[op]["contract"],
                "limitation": reviewed[op].get("limitation", ""),
                **{
                    key: row[key]
                    for key in (
                        "operation",
                        "module",
                        "mode",
                        "representation",
                        "convention",
                        "order",
                        "axis",
                        "limit",
                    )
                },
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


def results(expected, reports):
    """A passing test without its designated assertion is a coverage gap."""
    for case in expected:
        phases = reports.get(case["nodeid"], {})
        status = "gap"
        if any(report.failed for report in phases.values()):
            status = "failed"
        elif any(
            report.skipped or hasattr(report, "wasxfail") for report in phases.values()
        ):
            status = "skipped"
        elif set(phases) == {"setup", "call", "teardown"}:
            marker = ("verified_contract", (case["requirement"], case["module"]))
            if marker in phases["call"].user_properties:
                status = "passed"
        yield {**case, "status": status}


if __name__ == "__main__":
    write_csv(sys.stdout, list(cases(load_catalog(), load_catalog(REGISTRY))))
