"""Exercise import direction and optional dependencies without loading backends."""

from __future__ import annotations

import ast
import subprocess
import sys
from collections.abc import Iterator
from graphlib import TopologicalSorter
from importlib.util import resolve_name
from pathlib import Path

import pytest

import quatops

PACKAGE = Path(quatops.__file__).parent
ROOT = Path(__file__).resolve().parents[1]


def _imports(tree: ast.Module, package: str) -> Iterator[str]:
    # Include local imports and TYPE_CHECKING blocks so moving an import
    # inside a function or a guard cannot disguise a cycle.
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield alias.name
        elif isinstance(node, ast.ImportFrom):
            base = resolve_name("." * node.level + (node.module or ""), package)
            yield base
            for alias in node.names:
                yield f"{base}.{alias.name}"


def test_first_party_imports_are_acyclic() -> None:
    modules = {}
    for root in (PACKAGE, ROOT / "scripts", ROOT / "tests", ROOT / "experiments"):
        for path in root.rglob("*.py"):
            name = ".".join(path.relative_to(root.parent).with_suffix("").parts)
            modules[name.removesuffix(".__init__")] = path

    graph = TopologicalSorter()
    for name, path in modules.items():
        package = name if path.name == "__init__.py" else name.rpartition(".")[0]
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for target in _imports(tree, package):
            if name == "quatops" or name.startswith("quatops."):
                assert target.split(".")[0] not in {
                    "tests", "scripts", "experiments", "qualification",
                    "imu_error_model", "quatops_estimation",
                }, name
            if target in modules and target != name:
                graph.add(name, target)
    graph.prepare()  # CycleError includes the actual dependency path.


@pytest.mark.parametrize("eager", [False, True] if sys.version_info >= (3, 15) else [True])
def test_exact_dot_fallback_without_optional_dependencies(eager: bool) -> None:
    """Run the cold and exceptional paths with only the standard library."""
    script = """
import sys
sys.path.insert(0, sys.argv[1])
eager = sys.argv[2] == "True"
if eager and sys.version_info >= (3, 15):
    sys.set_lazy_imports_filter(lambda *args: False)
from quatops.python import hamilton
assert "numpy" not in sys.modules and "numba" not in sys.modules
assert ("fractions" in sys.modules) == eager
assert hamilton.dot((1e300, 1e300, 1., 0.), (1e300, -1e300, 1., 0.)) == 1.0
assert "fractions" in sys.modules
"""
    subprocess.run(
        [sys.executable, "-I", "-S", "-c", script, str(PACKAGE.parent), str(eager)],
        check=True,
    )


def test_deferred_module_declarations_are_static() -> None:
    for path in PACKAGE.rglob("*.py"):
        source = path.read_text(encoding="utf-8")
        if "__lazy_modules__" not in source:
            continue
        tree = ast.parse(source)
        statements = [
            node for node in tree.body
            if not (isinstance(node, ast.ImportFrom) and node.module == "__future__")
        ]
        if ast.get_docstring(tree) is not None:
            statements.pop(0)
        declaration = statements[0]
        assert isinstance(declaration, ast.Assign), path
        assert len(declaration.targets) == 1
        target = declaration.targets[0]
        assert isinstance(target, ast.Name) and target.id == "__lazy_modules__"
        names = ast.literal_eval(declaration.value)
        assert names == sorted(set(names)), path
        assert all(name and not name.startswith(".") for name in names)
        assert set(names) <= set(_imports(tree, "quatops")), path
