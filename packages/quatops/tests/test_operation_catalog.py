"""Check the alpha catalog against the actual import surfaces."""

from __future__ import annotations

import csv
import importlib
import inspect
import io
import json
import re
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

from scripts import ROOT, SOLA_EQUATIONS, sola
from scripts.core_catalog import find_operations, load_catalog, matrix, rows, write_csv
from tests.oracle_support import BACKENDS


@pytest.mark.parametrize("name,backend,is_jpl,is_numpy,first", BACKENDS)
def test_catalog_matches_exports(
    name: str, backend: ModuleType, is_jpl: bool, is_numpy: bool, first: bool
) -> None:
    module = importlib.import_module(name)
    catalog = load_catalog()
    convention = "JPL" if is_jpl else "Hamilton"
    representation = next(
        (kind for kind in ("numpy", "namedtuple", "dataclass") if kind in name), "tuple"
    )
    assert catalog["backends"][name] == {
        "mode": "vectorized" if is_numpy else "scalar",
        "convention": convention,
        "representation": representation,
        "order": name.split(".")[-1] if is_numpy else ("xyzw" if is_jpl else "wxyz"),
        "axis": ("first" if first else "last") if is_numpy else "none",
        "path": "canonical"
        if name.startswith(("quatops.python.", "quatops.types.", "quatops.numpy."))
        else "alias",
    }
    expected = {
        key
        for key, op in catalog["operations"].items()
        if convention in op["conventions"]
    }
    for operation in expected:
        function = getattr(module, operation)
        assert inspect.isfunction(function)
        assert function.__module__.startswith("quatops.")
        # Component-first adapters prepend layout help to the underlying summary.
        doc = inspect.getdoc(inspect.unwrap(function)) or ""
        summary = doc.split("\n\n", 1)[0]
        labels = set(re.findall(r"\b(?:Hamilton|JPL)\b", summary))
        if labels:
            assert convention in labels, (name, operation, summary)
        if operation in ("scalar_part", "vector_part"):
            orders = set(re.findall(r"\b(?:wxyz|xyzw)\b", summary))
            assert not orders or catalog["backends"][name]["order"] in orders, (name, summary)
    if not is_numpy:
        expected.update(("Quaternion", "AxisAngle", "RotVec", "EulerResult"))
        if representation == "tuple":
            expected.add("Vector")
    assert set(module.__all__) == expected
    if is_numpy:
        convention = "jpl" if is_jpl else "hamilton"
        order = name.split(".")[-1]
        suffix = "_components_first" if first else ""
        alias = importlib.import_module(f"quatops.{convention}.numpy_{order}{suffix}")
        for key in expected:
            assert getattr(alias, key) is getattr(module, key), key


@pytest.mark.parametrize("name", [row.name for row in BACKENDS])
def test_backend_can_be_first_import(name: str) -> None:
    script = f"""import sys
from pathlib import Path
from types import ModuleType
import {name} as api
assert "scripts.core_catalog" not in sys.modules
q = api.from_rotvec((0, 0, 0))
assert tuple(api.rotate(q, (1, 2, 3))) == (1, 2, 3)
"""
    if not name.startswith("quatops.numpy."):
        script += "assert 'numpy' not in sys.modules\n"
    subprocess.run([sys.executable, "-c", script], check=True)


def test_only_a_designated_check_counts_as_primary_evidence() -> None:
    evidence = {("quatops.scalar", "rotate"): {"test_setup": "setup-id"}}
    inventory = list(rows(load_catalog(), evidence))
    assert all(row["expected_test"] for row in inventory)
    assert all(row["status"] == "gap" for row in inventory)
    rotate = next(row for row in inventory if row["other_calls"])
    assert rotate["module"] == "quatops.scalar"
    assert rotate["operation"] == "rotate"
    assert rotate["limit"]
    evidence[("quatops.scalar", "rotate")][rotate["expected_test"]] = "primary-id"
    passed = [
        row for row in rows(load_catalog(), evidence) if row["status"] == "passed"
    ]
    assert len(passed) == 1
    assert passed[0]["primary"] == "primary-id"
    assert passed[0]["other_calls"] == ["setup-id"]


def test_all_documented_backends_have_oracle_entries() -> None:
    api = (ROOT / "docs" / "API.md").read_text(encoding="utf-8")
    table = api.split("### Alternative import paths")[1].split("### Python scalar")[0]
    expected = set()
    for line in table.splitlines():
        if line.startswith("| `quatops."):
            names = re.findall(r"`(quatops[.\w]+)`", line)
            # NumPy compatibility aliases are checked by identity above.
            expected.update(
                names[:1] if names[0].startswith("quatops.numpy.") else names
            )
    actual = [backend.name for backend in BACKENDS]
    assert len(actual) == len(set(actual))
    assert set(actual) == expected == set(load_catalog()["backends"])


def test_catalog_matches_guide_and_oracle_sources() -> None:
    catalog = load_catalog()
    assert set(catalog) == {"schema_version", "operations", "backends"}
    documented = {}
    shortcuts = set()
    category = ""
    for line in (ROOT / "docs/operations.md").read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            category = line[3:]
        if line.startswith("| "):
            _, task, names, rule, _ = line.split("|")
            for name in re.findall(r"`(\w+)`", names):
                if category == "Common tasks":
                    assert find_operations(catalog, task.strip(), {})[0]["operation"] == name
                    shortcuts.add(name)
                    continue
                assert name not in documented
                documented[name] = {
                    "category": category,
                    "task": task.strip(),
                    "rule": rule.strip(),
                    "conventions": ["JPL"]
                    if "JPL only" in task
                    else ["Hamilton", "JPL"],
                }
    assert shortcuts and shortcuts <= documented.keys()
    assert set(documented) == set(catalog["operations"])
    for name, op in catalog["operations"].items():
        assert set(op) - {"search_terms"} == set(documented[name]) | {"expected_test", "method", "limit"}
        if "search_terms" in op:
            terms = op["search_terms"]
            assert isinstance(terms, list) and terms
            assert all(isinstance(term, str) and term.strip() for term in terms)
            assert len(set(terms)) == len(terms)
        assert documented[name].items() <= op.items(), name
        assert isinstance(op["method"], str) and op["method"].strip()
        assert isinstance(op["limit"], str)
        path, test = op["expected_test"].split("::")
        assert f"def {test}(" in (ROOT / path).read_text(encoding="utf-8"), name


def test_duplicate_catalog_keys_fail(tmp_path: Path) -> None:
    path = tmp_path / "invalid.json"
    path.write_text('{"operations":{"rotate":{}, "rotate":{}}}', encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate catalog key: rotate"):
        load_catalog(path)


def test_expected_csv_round_trip() -> None:
    entries = list(matrix(load_catalog()))
    stream = io.StringIO()
    write_csv(stream, entries)
    assert list(csv.DictReader(io.StringIO(stream.getvalue()))) == entries
    assert all("status" not in entry for entry in entries)


def test_sola_groups_match_oracle_sources() -> None:
    groups = list(sola.groups(load_catalog()))
    assert {g["kind"] for g in groups} == {
        "context",
        "candidate",
        "identity",
    }
    checks = {
        f"tests/{path.name}::{test}"
        for path in (ROOT / "tests").glob("test_*_oracle.py")
        for test in re.findall(
            r"^def (test_sola_\w+)\(", path.read_text(encoding="utf-8"), re.MULTILINE
        )
    }
    assert {g["check"] for g in groups if g["kind"] == "identity"} == checks


@pytest.mark.parametrize(
    "old,new",
    [
        ("first,last,", "last,first,"),
        ("1,8,", "1,eight,"),
        ("1,8,", "2,8,"),
        ("228,229,", "228,228,"),
        ("scalar_part ", "unknown_operation "),
        ("candidate,,,", "candidate,rotate,primary,"),
        (
            "identity,add,tests/test_sola_oracle.py::test_sola_components,",
            "related,add,primary,",
        ),
        (
            "identity,add,tests/test_sola_oracle.py::test_sola_components,",
            "identity,add,primary,",
        ),
    ],
)
def test_invalid_sola_group_fails(tmp_path: Path, old: str, new: str) -> None:
    path = tmp_path / "invalid.csv"
    source = SOLA_EQUATIONS.read_text(encoding="utf-8")
    assert old in source
    path.write_text(source.replace(old, new, 1), encoding="utf-8")
    with pytest.raises(ValueError, match="Solà"):
        list(sola.groups(load_catalog(), path))


def test_sola_requires_matching_successful_call_per_backend() -> None:
    catalog = load_catalog()
    entries = list(rows(catalog, {}))
    links = list(sola.results(catalog, entries))
    assert all(link["status"] == "gap" for link in links)
    sample = next(link for link in links if link["kind"] == "identity")
    pair = sample["module"], sample["operation"]
    for module in ("wrong.backend", sample["module"]):
        calls = {pair: {sample["check"]: f"{sample['check']}[{module}]"}}
        measured = sola.results(catalog, rows(catalog, calls))
        passed = [link for link in measured if link["status"] == "passed"]
        assert passed == [
            {**link, "status": "passed"}
            for link in links
            if link["nodeid"] == sample["nodeid"]
            and link["operation"] == pair[1]
            and module == pair[0]
        ]


@pytest.mark.parametrize(
    "query, module, operations",
    [
        (
            "--find rotate --convention Hamilton --representation tuple",
            "quatops.python.hamilton",
            {"rotate"},
        ),
        (
            "--find interpolate --convention JPL --representation numpy --order xyzw --axis last",
            "quatops.numpy.jpl.xyzw",
            {"nlerp", "slerp", "squad"},
        ),
        (
            "--find MULTIPLY --convention hamilton --order xyzw --axis first",
            "quatops.numpy.hamilton.components_first.xyzw",
            {"multiply"},
        ),
        ("--find from_hamilton --convention Hamilton", "", set()),
        (
            "--find rotate --convention jpl --representation tuple --order wxyz",
            "",
            set(),
        ),
    ],
)
def test_find_canonical_operations(
    query: str, module: str, operations: set[str]
) -> None:
    result = subprocess.check_output(
        [sys.executable, "-S", "-m", "scripts.core_catalog", *query.split()],
        cwd=ROOT,
        text=True,
    )
    matches = json.loads(result)
    assert {row["operation"] for row in matches} == operations
    assert len(matches) == len(operations)
    for row in matches:
        assert row["module"] == module
        assert row["path"] == "canonical"
        assert row["expected_test"] and "limit" in row and "status" not in row
        assert callable(getattr(importlib.import_module(module), row["operation"]))


def test_search_compound_names_and_filters() -> None:
    catalog = load_catalog()
    for name in catalog["operations"]:
        if "_" in name:
            matches = find_operations(catalog, name.replace("_", " "), {})
            assert {row["operation"] for row in matches} == {name}
    assert not find_operations(catalog, "from Hamilton", {"convention": "hamilton"})
    assert not find_operations(catalog, "Hamilton to JPL", {"convention": "hamilton"})


@pytest.mark.parametrize(
    "phrase, expected",
    [
        ("rotate a vector", {"rotate"}),
        ("rotate vector", {"rotate"}),
        ("compose rotations", {"multiply"}),
        ("quaternion multiplication", {"multiply"}),
        ("AXIS-angle", {"from_axis_angle", "to_axis_angle"}),
        ("rotation matrix", {"from_rotation_matrix", "to_rotation_matrix"}),
        ("quaternion to matrix", {"to_rotation_matrix"}),
        ("angular velocity", {"integrate_angular_velocity", "integrate_angular_velocity_samples"}),
        ("integrate gyro", {"integrate_angular_velocity", "integrate_angular_velocity_samples"}),
        ("yaw  pitch roll", {"from_euler", "to_euler"}),
        ("Hamilton to JPL", {"from_hamilton"}),
        ("JPL to Hamilton", {"to_hamilton"}),
    ],
)
def test_task_search_prioritizes_direct_matches(phrase: str, expected: set[str]) -> None:
    matches = find_operations(load_catalog(), phrase, {})
    assert {row["operation"] for row in matches[:len(expected)]} == expected
    assert all("search_terms" not in row for row in matches)


def test_cli_recommends_hamilton_without_losing_alternatives() -> None:
    output = subprocess.check_output(
        [sys.executable, "-S", "-m", "scripts.core_catalog", "--find", "compose rotations"],
        cwd=ROOT,
        text=True,
    )
    matches = json.loads(output)
    modules = [row["module"] for row in matches]
    assert modules[:2] == ["quatops.python.hamilton", "quatops.numpy.hamilton.wxyz"]
    assert modules.index("quatops.python.jpl") > modules.index("quatops.types.hamilton_namedtuple")
    assert set(modules) == {
        name for name, backend in load_catalog()["backends"].items()
        if backend["path"] == "canonical"
    }


@pytest.mark.parametrize("name", [row.name for row in BACKENDS])
def test_public_equation_citations(name: str) -> None:
    """Every mapped operation cites at least one of its own exact equation groups."""
    catalog = load_catalog()
    index = sola.references(catalog)
    module = importlib.import_module(name)
    for operation in set(module.__all__) & catalog["operations"].keys():
        function = getattr(module, operation)
        assert inspect.isfunction(function)
        doc = inspect.getdoc(function) or ""
        citations = re.findall(r"Solà \(2017\), Eqs?\. (\d+)(?:–(\d+))?\b", doc)
        # A direct alias shares the original docstring, but receives no test credit.
        owner = operation
        original = function.__name__
        if operation not in index and getattr(module, original, None) is function:
            owner = original
        allowed = {(item["first"], item["last"]) for item in index.get(owner, [])}
        assert bool(citations) == bool(allowed), (name, operation)
        assert len(citations) == doc.count("Solà"), (name, operation)
        for first, last in citations:
            assert (first, last or first) in allowed, (name, operation, first, last)


@pytest.mark.parametrize(
    "operation,representation,groups",
    [
        ("to_hamilton", "tuple", ["146", "156"]),
        ("slerp", "numpy", ["124"]),
        ("from_mrp", "tuple", []),
    ],
)
def test_offline_reference_lookup(
    operation: str, representation: str, groups: list[str]
) -> None:
    result = subprocess.check_output(
        [
            sys.executable, "-S", "-m", "scripts.core_catalog",
            "--find", operation, "--references", "--convention", "JPL",
            "--representation", representation,
        ],
        cwd=ROOT,
        text=True,
    )
    matches = json.loads(result)
    assert matches
    for row in matches:
        assert row["operation"] == operation
        assert [ref["first"] for ref in row["sola"]] == groups
        for ref in row["sola"]:
            assert ref["url"] == f"https://arxiv.org/pdf/1711.02508v1#page={ref['page']}"
            assert ref["nodeid"] == f"{ref['check']}[{row['module']}]"
            assert "status" not in ref
