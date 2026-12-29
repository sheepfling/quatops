"""Audit importable estimator APIs in editable and installed distributions."""

import ast
import json
from importlib import import_module
from inspect import getsource, isclass, isfunction
from pathlib import Path
from pkgutil import iter_modules
from typing import TypeAliasType, get_type_hints

import pytest

import quatops_estimation


@pytest.mark.parametrize(
    "name",
    [
        info.name
        for info in iter_modules(quatops_estimation.__path__)
        if not info.name.startswith("_")
    ],
)
def test_public_contract(name: str) -> None:
    module = import_module(f"quatops_estimation.{name}")
    nodes = ast.parse(getsource(module)).body
    assert module.__doc__
    declaration = next(
        node for node in nodes[1:] if not isinstance(node, (ast.Import, ast.ImportFrom))
    )
    assert isinstance(declaration, ast.Assign) and len(declaration.targets) == 1
    assert (
        isinstance(declaration.targets[0], ast.Name)
        and declaration.targets[0].id == "__all__"
    )
    names = ast.literal_eval(declaration.value)
    assert names == module.__all__
    assert len(names) == len(set(names))
    for symbol in names:
        assert not symbol.startswith("_")
        item = getattr(module, symbol)
        if isinstance(item, TypeAliasType):
            assert item.__value__ is not None
        if isfunction(item) or isclass(item):
            assert item.__doc__, symbol
            get_type_hints(item)
        if isclass(item):
            for key, member in vars(item).items():
                if key.startswith("_") and key not in ("__init__", "__call__"):
                    continue
                if isinstance(member, (classmethod, staticmethod)):
                    member = member.__func__
                if isinstance(member, property):
                    member = member.fget
                if isfunction(member):
                    get_type_hints(member)


def test_estimator_catalog() -> None:
    project = Path(__file__).resolve().parents[1]
    rows = json.loads((project / "docs/catalog.json").read_text(encoding="utf-8"))
    public = sorted(
        f"quatops_estimation.{info.name}"
        for info in iter_modules(quatops_estimation.__path__)
        if not info.name.startswith("_")
    )
    assert [row["module"] for row in rows] == public
    for row in rows:
        module = import_module(row["module"])
        assert row["task"] and row["entry_points"] and row["tests"]
        assert set(row["entry_points"]) <= set(module.__all__)
        assert (project / row["guide"]).is_file()
        for test in row["tests"]:
            assert (project / test).is_file()
