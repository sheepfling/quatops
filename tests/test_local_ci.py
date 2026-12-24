"""Exercise the checkout command without installing tools or launching nested CI."""

from __future__ import annotations

import csv
import io
import subprocess
import sys
from pathlib import Path
from typing import NoReturn

import pytest

from scripts import ci

if sys.version_info >= (3, 11):
    import tomllib
else:
    import tomli as tomllib


def test_clean_checkout_then_repeat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    python = tmp_path / "env" / "python"
    monkeypatch.setattr(ci, "VENV", python.parent)
    monkeypatch.setattr(ci, "PYTHON", python)
    calls = []
    monkeypatch.setattr(ci, "run", lambda *args: calls.append(args))

    assert ci.main([]) == 0
    assert calls[0] == (sys.executable, "venv", str(python.parent))
    assert calls[2][-2:] == ("-e", ".[dev,typecheck]")
    assert all(command[0] == python for command in calls[1:])
    checks = calls[3:]
    assert [c[1] for c in checks] == [
        "ruff",
        "mypy",
        "pyright",
        "scripts.verify_core",
        "pytest",
    ]
    assert {"src/quatops", "scripts"} <= set(checks[1])
    consumers = Path("tests/typing_tests").glob("*consumer.py")
    assert {path.as_posix() for path in consumers} <= set(checks[1])
    assert "--require-complete" in checks[3]

    python.parent.mkdir()
    python.touch()
    calls.clear()
    assert ci.main([]) == 0
    assert calls == checks


def test_current_stops_and_reports_failed_check(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def fail(python: Path, module: str, *args: str) -> NoReturn:
        assert python == Path(sys.executable)
        assert module == "ruff"
        raise subprocess.CalledProcessError(7, module)

    monkeypatch.setattr(ci, "run", fail)
    assert ci.main(["--current"]) == 7
    assert "-m scripts.ci --current lint" in capsys.readouterr().err


def test_current_cannot_install_into_host() -> None:
    with pytest.raises(SystemExit) as result:
        ci.main(["--current", "setup"])
    assert result.value.code == 2


def test_numba_uses_both_versions_and_distinct_reports(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = []
    monkeypatch.setattr(ci, "numba_python", lambda version: f"python{version}")
    monkeypatch.setattr(ci, "run", lambda *args: calls.append(args))
    assert ci.main(["numba"]) == 0
    assert len(calls) == 4
    for i, version in enumerate(("3.12", "3.15")):
        verify, tests = calls[2 * i : 2 * i + 2]
        assert verify == (
            f"python{version}",
            "scripts.verify_core",
            "--require-complete",
            "--output",
            f"build/numba/{version}",
        )
        assert tests[:2] == (verify[0], "pytest")
        assert "tests/test_numba_optional_import.py" in tests
        assert "tests/test_numba_compatibility.py" in tests
        assert "tests/test_numba_remaining_coverage.py" in tests
        assert ("tests/test_numba_report.py" in tests) == (
            ci.ROOT / "experiments"
        ).is_dir()


def test_numba_rejects_wrong_interpreter(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(ci, "ROOT", tmp_path)
    python = tmp_path / ".venv-numba-3.12" / ci.VENV_PYTHON
    python.parent.mkdir(parents=True)
    python.touch()
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "3.15\n")
    assert ci.main(["numba"]) == 1
    assert "expected 3.12" in capsys.readouterr().err


def test_numba_reuses_environment_until_dependencies_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ci, "ROOT", tmp_path)
    python = tmp_path / ".venv-numba-3.12" / ci.VENV_PYTHON
    python.parent.mkdir(parents=True)
    python.touch()
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "3.12\n")
    calls = []
    monkeypatch.setattr(ci, "run", lambda *args: calls.append(args))
    project = tmp_path / "pyproject.toml"
    project.write_text("v1")
    assert ci.numba_python("3.12") == python
    assert ci.numba_python("3.12") == python
    assert len(calls) == 1
    project.write_text("v2")
    assert ci.numba_python("3.12") == python
    assert len(calls) == 2


@pytest.mark.parametrize(
    "command,key",
    [("core_catalog", "operation"), ("behavior_contracts", "requirement")],
)
def test_catalog_exports_work_without_site_packages(command: str, key: str) -> None:
    """Both module entry points must work before installing the development extras."""
    output = subprocess.check_output(
        [sys.executable, "-S", "-m", f"scripts.{command}"], cwd=ci.ROOT, text=True
    )
    rows = csv.DictReader(io.StringIO(output))
    first = next(rows)
    assert first[key] and first["module"]
    assert "status" not in first


def test_alpha_python_floor() -> None:
    """The baseline is intentional even when local verification uses newer Python."""
    with (ci.ROOT / "pyproject.toml").open("rb") as stream:
        project = tomllib.load(stream)
    assert project["project"]["requires-python"] == ">=3.9"
    assert project["tool"]["ruff"]["target-version"] == "py39"
    assert project["tool"]["pyright"]["pythonVersion"] == "3.9"
    workflow = ci.ROOT / ".github/workflows/ci.yml"
    if workflow.exists():  # The source distribution excludes the workflow.
        assert 'python-version: ["3.9",' in workflow.read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "args,check",
    [(["--package", "quatops-estimation"], "all"), (["qualification"], "qualification")],
)
def test_estimation_checks_use_separate_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, args: list[str], check: str
) -> None:
    monkeypatch.setattr(ci, "ROOT", tmp_path)
    with pytest.raises(SystemExit, match="2"):
        ci.main(args)  # The core source archive omits the estimator.
    if sys.version_info < (3, 12):
        return
    (tmp_path / "qualification").mkdir()
    (tmp_path / "qualification/ci.py").touch()
    calls = []
    monkeypatch.setattr(subprocess, "call", lambda command, cwd: calls.append(command) or 1)
    assert ci.main(args) == 1
    assert calls == [[sys.executable, "-m", "qualification.ci", check]]
