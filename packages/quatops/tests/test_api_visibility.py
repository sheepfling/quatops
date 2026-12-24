"""Enforce the visibility contract on the actual installed QuatOps package."""

from __future__ import annotations

import ast
import importlib
import inspect
import subprocess
import sys
from pathlib import Path
from typing import Any, TypeVar, get_args, get_origin, get_type_hints

import pytest

import quatops
from quatops.python import hamilton
from quatops.typing import EulerResult

PACKAGE = Path(quatops.__file__).parent
MODULES = {
    ".".join(
        ("quatops", *path.relative_to(PACKAGE).with_suffix("").parts)
    ).removesuffix(".__init__"): path
    for path in sorted(PACKAGE.rglob("*.py"))
}


def _declared_exports(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    assert ast.get_docstring(tree), f"{path} needs a module docstring"
    statements = iter(tree.body[1:])
    for node in statements:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            continue
        if (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Name)
            and node.test.id == "TYPE_CHECKING"
            and not node.orelse
            and all(isinstance(n, (ast.Import, ast.ImportFrom)) for n in node.body)
        ):
            continue
        break
    else:
        pytest.fail(f"{path} has no public export declaration")
    assert isinstance(node, ast.Assign), (
        f"{path}: put __all__ immediately after imports"
    )
    assert len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
    assert node.targets[0].id == "__all__"
    assert isinstance(node.value, (ast.List, ast.Tuple))
    assert all(
        isinstance(item, ast.Constant) and isinstance(item.value, str)
        for item in node.value.elts
    ), "Use literal export names"
    for statement in statements:
        assert not isinstance(statement, (ast.Import, ast.ImportFrom)), path
        assert not any(
            isinstance(n, ast.Name)
            and n.id == "__all__"
            and isinstance(n.ctx, ast.Store)
            for n in ast.walk(statement)
        ), f"{path} must declare __all__ once"
    return list(ast.literal_eval(node.value))


@pytest.mark.parametrize("name", MODULES)
def test_module_visibility(name: str) -> None:
    module = importlib.import_module(name)
    private = any(part.startswith("_") for part in name.split("."))
    if not private:
        if not MODULES[name].read_text(encoding="utf-8").strip() and hasattr(
            module, "__path__"
        ):
            return
        assert "__all__" in vars(module), name
        assert _declared_exports(MODULES[name]) == list(module.__all__), name
    exports = getattr(module, "__all__", ())
    assert isinstance(exports, (list, tuple))
    assert all(isinstance(key, str) for key in exports)
    assert len(exports) == len(set(exports))
    # A package can defer loading submodules until a star import requests them.
    if hasattr(module, "__path__"):
        __import__(name, fromlist=["*"])
    for key in exports:
        assert key == "__version__" or not key.startswith("_"), key
        assert hasattr(module, key), key
        value = getattr(module, key)
        if not private and (inspect.isfunction(value) or inspect.isclass(value)):
            assert inspect.getdoc(value), f"{name}.{key} needs a docstring"


@pytest.mark.parametrize("name", MODULES)
def test_external_imports_use_public_names(name: str) -> None:
    """Check the original import path even when a dependency is locally aliased."""
    tree = ast.parse(MODULES[name].read_text(encoding="utf-8"))
    dependencies = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            if node.level or node.module == "__future__":
                continue
            paths = [f"{node.module}.{item.name}" for item in node.names]
        elif isinstance(node, ast.Import):
            paths = [item.name for item in node.names]
        else:
            continue
        for path, item in zip(paths, node.names):
            parts = path.split(".")
            if parts[0] == "quatops":
                continue
            assert all(part != "*" and not part.startswith("_") for part in parts), path
            dependencies.add(item.asname or item.name.split(".")[0])

    for node in ast.walk(tree):
        if not isinstance(node, ast.Attribute) or not node.attr.startswith("_"):
            continue
        if node.attr.endswith("__"):
            continue
        base = node.value
        while isinstance(base, ast.Attribute):
            base = base.value
        if isinstance(base, ast.Name):
            assert base.id not in dependencies, ast.unparse(node)


def test_extended_operations_can_load_before_scalar() -> None:
    script = """
import quatops._advanced as impl
from quatops import scalar
assert impl.from_euler is scalar.from_euler
"""
    subprocess.run([sys.executable, "-c", script], check=True)


@pytest.mark.parametrize(
    "path",
    [
        "quatops.scalar",
        "quatops.hamilton.scalar",
        "quatops.jpl.scalar",
        "quatops.python.hamilton",
        "quatops.python.jpl",
    ],
)
def test_tuple_backends_share_structural_types(path: str) -> None:
    """Equal tuple shapes alone would also pass with duplicate alias definitions."""
    module = importlib.import_module(path)
    for name in ("Quaternion", "Vector", "AxisAngle", "RotVec"):
        assert name in module.__all__
        assert getattr(module, name) is getattr(hamilton, name)


def test_public_annotation_types_are_importable() -> None:
    """Check resolved identities, including types re-exported from private modules."""
    exports: dict[str, Any] = {}
    for name in MODULES:
        if any(part.startswith("_") for part in name.split(".")):
            continue
        module = __import__(name, fromlist=["*"])
        for key in getattr(module, "__all__", ()):
            exports[f"{name}.{key}"] = getattr(module, key)
    public_ids = {id(value) for value in exports.values()}

    def check_type(hint: Any, where: str) -> None:
        origin = get_origin(hint) or hint
        if getattr(origin, "__module__", "").split(".")[0] == "quatops":
            assert id(origin) in public_ids, (
                f"{where} requires a public path for {origin}"
            )
        if isinstance(hint, TypeVar):
            check_type(hint.__bound__, where)
            for item in hint.__constraints__:
                check_type(item, where)
        for arg in get_args(hint):
            check_type(arg, where)

    def check_hints(obj: Any, where: str) -> None:
        hints = get_type_hints(obj)
        if where.endswith(".to_euler_with_status"):
            assert hints["return"] is EulerResult, where
        if inspect.isfunction(obj) and where in exports:
            expected = set(inspect.signature(obj).parameters) | {"return"}
            assert expected <= hints.keys(), (where, expected - hints.keys())
        for key, hint in hints.items():
            if not inspect.isclass(obj) or not key.startswith("_"):
                check_type(hint, f"{where}.{key}")

    for path, value in exports.items():
        if inspect.isfunction(value) or inspect.isclass(value):
            check_hints(value, path)
        else:
            check_type(value, path)  # Includes public type aliases.
        if inspect.isclass(value):
            for name, member in vars(value).items():
                if name.startswith("_") and name not in ("__init__", "__new__"):
                    continue
                if isinstance(member, property):
                    member = member.fget
                elif isinstance(member, (classmethod, staticmethod)):
                    member = member.__func__
                if inspect.isfunction(member):
                    check_hints(member, f"{path}.{name}")
