"""Enforce the visibility contract on the actual installed QuatOps package."""

from __future__ import annotations

import ast
import importlib
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

import quatops

PACKAGE = Path(quatops.__file__).parent
MODULES = {
    ".".join(
        ("quatops", *path.relative_to(PACKAGE).with_suffix("").parts)
    ).removesuffix(".__init__"): path
    for path in sorted(PACKAGE.rglob("*.py"))
}


@pytest.mark.parametrize("name", MODULES)
def test_module_visibility(name: str) -> None:
    module = importlib.import_module(name)
    private = any(part.startswith("_") for part in name.split("."))
    if not private:
        assert "__all__" in vars(module), name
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
    for key, value in vars(module).items():
        if key.startswith("_") or key in exports:
            continue
        # Python binds imported children on their parent, regardless of __all__.
        if isinstance(value, ModuleType) and value.__name__ == f"{name}.{key}":
            continue
        pytest.fail(f"{name}.{key} must be exported or prefixed with an underscore")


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
