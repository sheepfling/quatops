"""Guard against silently shrinking the pilot or mistaking test reach for proof."""

from __future__ import annotations

from typing import Literal

import pytest

from scripts import REGISTRY, ROOT
from scripts.behavior_contracts import cases, results
from scripts.core_catalog import load_catalog
from tests.test_algebra_contracts import ALGEBRA
from tests.test_algebra_contracts import PARAMETERS as ALGEBRA_CASES
from tests.test_analytic_contracts import ANALYTIC
from tests.test_analytic_contracts import PARAMETERS as ANALYTIC_CASES
from tests.test_attitude_contracts import ATTITUDE
from tests.test_attitude_contracts import PARAMETERS as ATTITUDE_CASES
from tests.test_conversion_contracts import CONVERSIONS, PARAMETERS
from tests.test_estimation_contracts import ESTIMATION
from tests.test_estimation_contracts import PARAMETERS as ESTIMATION_CASES
from tests.test_rotate_contracts import (
    ACTION,
    ALL,
    ARRAY_INVALID,
    BATCH,
    DISPATCH,
    INVALID,
    NUMPY_MODULES,
)


def test_registry_matches_independently_defined_rotate_cases() -> None:
    registry = load_catalog(REGISTRY)
    expected = {
        f"tests/test_rotate_contracts.py::test_{test}[{module}-{variant}]"
        for test, modules, variants in (
            ("action", ALL, ACTION),
            ("rejection", ALL, INVALID),
            ("rejection", NUMPY_MODULES, ARRAY_INVALID),
            ("batch", NUMPY_MODULES, BATCH),
            ("dispatch", NUMPY_MODULES, DISPATCH),
        )
        for module in modules
        for variant in variants
    }
    expanded = list(cases(load_catalog(), registry))
    nodes = [
        row["nodeid"]
        for row in expanded
        if row["operation"] == "rotate" and not row["batch_size"]
    ]
    assert len(nodes) == len(set(nodes))
    assert set(nodes) == expected
    for review in registry["reviewed"].values():
        assert (ROOT / review["contract"].split("#")[0]).is_file()


@pytest.mark.parametrize("problem", ["unknown", "selector", "route", "missing_backend"])
def test_invalid_registry_fails(problem: str) -> None:
    registry = load_catalog(REGISTRY)
    catalog = load_catalog()
    if problem == "unknown":
        registry["reviewed"].clear()
    elif problem == "selector":
        registry["requirements"]["rotate.action"]["mode"] = "typo"
    elif problem == "route":
        registry["requirements"]["rotate.compiled"]["route"] = "typo"
    else:
        registry["requirements"] = {
            "rotate.compiled": registry["requirements"]["rotate.compiled"]
        }
    with pytest.raises(ValueError):
        list(cases(catalog, registry))


@pytest.mark.parametrize(
    "problem,status",
    [
        ("none", "passed"),
        ("skipped", "skipped"),
        ("teardown", "failed"),
        ("wrong_backend", "gap"),
        ("missing_assertion", "gap"),
        ("wrong_case", "gap"),
        ("missing_test", "gap"),
        ("missing_teardown", "gap"),
    ],
)
def test_requires_exact_assertion_and_complete_test(problem: str, status: str) -> None:
    case = next(
        c
        for c in cases(load_catalog(), load_catalog(REGISTRY))
        if c["requirement"] == "rotate.zero_quaternion"
    )
    assertion = (case["requirement"], case["module"])
    if problem == "wrong_backend":
        assertion = (case["requirement"], "wrong")
    properties = (
        [] if problem == "missing_assertion" else [("verified_contract", assertion)]
    )
    phases: dict[str, pytest.TestReport] = {}
    for phase in ("setup", "call", "teardown"):
        outcome: Literal["passed", "failed", "skipped"] = "passed"
        if problem == phase:
            outcome = "failed"
        elif problem == "skipped":
            outcome = "skipped"
        phases[phase] = pytest.TestReport(
            nodeid=case["nodeid"],
            location=("contract.py", 0, "test_contract"),
            keywords={},
            outcome=outcome,
            longrepr=None,
            when=phase,
            user_properties=properties,
        )
    if problem == "missing_teardown":
        del phases["teardown"]
    node = case["nodeid"] if problem != "wrong_case" else "another_case"
    reports = {} if problem == "missing_test" else {node: phases}
    assert next(results([case], reports))["status"] == status


@pytest.mark.parametrize(
    "category,suite,operations,parameters",
    [
        ("Storage and rotation conversions", "conversion", CONVERSIONS, PARAMETERS),
        ("Algebra", "algebra", ALGEBRA, ALGEBRA_CASES),
        (
            "Attitude comparison, interpolation and rates",
            "attitude",
            ATTITUDE,
            ATTITUDE_CASES,
        ),
        (
            "Alignment, estimation and sampling",
            "estimation",
            ESTIMATION,
            ESTIMATION_CASES,
        ),
        ("Analytic functions", "analytic", ANALYTIC, ANALYTIC_CASES),
    ],
)
def test_registry_matches_independent_cases(
    category: str,
    suite: str,
    operations: tuple[str, ...],
    parameters: list[tuple[str, str]],
) -> None:
    catalog = load_catalog()
    registry = load_catalog(REGISTRY)
    family = {
        op for op, spec in catalog["operations"].items() if spec["category"] == category
    }
    assert family == set(operations) | ({"rotate"} if suite == "conversion" else set())
    assert family <= registry["reviewed"].keys()
    expected = {
        f"tests/test_{suite}_contracts.py::test_{suite}[{module}-{key}]"
        for module, key in parameters
    }
    actual = [
        case["nodeid"]
        for case in cases(catalog, registry)
        if case["operation"] in operations and not case["batch_size"]
    ]
    assert len(actual) == len(expected) == len(parameters)
    assert set(actual) == expected


def test_repeated_group_member_is_rejected() -> None:
    registry = load_catalog(REGISTRY)
    group = registry["groups"]["order"]["operations"]
    group.append(group[0])
    with pytest.raises(ValueError, match="Duplicate requirement"):
        list(cases(load_catalog(), registry))


def test_group_prefix_cannot_duplicate_a_requirement() -> None:
    registry = load_catalog(REGISTRY)
    registry["groups"]["algebra.batch"]["operations"].append("from_rotvec")
    with pytest.raises(ValueError, match="Duplicate requirement: from_rotvec.batch"):
        list(cases(load_catalog(), registry))


def test_dispatch_inventory_covers_each_numpy_pair_and_core_kernel() -> None:
    from quatops import _numpy
    from scripts.core_catalog import matrix

    catalog = load_catalog()
    probes = [c for c in cases(catalog, load_catalog(REGISTRY)) if c["batch_size"]]
    expected = {
        (row["module"], row["operation"])
        for row in matrix(catalog)
        if row["path"] == "canonical" and row["mode"] == "vectorized"
    }
    actual = {
        (c["module"], c["operation"]) for c in probes if c["variant"] == "dispatch"
    }
    assert actual == expected
    assert len(probes) == len({c["nodeid"] for c in probes})
    accelerated = {
        (c["module"], c["variant"], c["operation"])
        for c in probes
        if c["route"] == "numba"
    }
    failures = {
        (c["module"], c["variant"].removesuffix("_failure"), c["operation"])
        for c in probes
        if c["route"] == "fallback"
    }
    assert accelerated == failures
    for variant, ops in (
        ("dispatch_parallel", {"rotation_distance", "rotations_equivalent"}),
        ("dispatch_integer", {"power", "pow_real"}),
    ):
        assert {(m, op) for m, v, op in accelerated if v == variant} == {
            (m, op) for m, op in expected if op in ops
        }
    observed = {
        kernel
        for c in probes
        if c["route"] == "numba"
        for kernel in c["kernels"].split()
    }
    assert observed == (_numpy._NUMBA_ROTATION_KERNEL_NAMES - {"engine_axis_map"}) | {
        "multiply",
        "rotate",
    }


@pytest.mark.parametrize(
    "field,value",
    [
        ("batch_size", 0),
        ("kernels", {"wxyz": []}),
        ("kernels", ["norm", "norm"]),
        ("on_failure", ["norm"]),
    ],
)
def test_invalid_dispatch_probe_fails(field: str, value: object) -> None:
    registry = load_catalog(REGISTRY)
    registry["dispatch"]["norm.dispatch"][field] = value
    with pytest.raises(ValueError):
        list(cases(load_catalog(), registry))
