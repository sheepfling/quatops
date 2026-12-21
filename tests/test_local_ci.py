"""Exercise the checkout command without installing tools or launching nested CI."""

import subprocess
import sys
from pathlib import Path

import pytest

from scripts import ci


def test_clean_checkout_then_repeat(tmp_path, monkeypatch):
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
    assert "--require-complete" in checks[3]

    python.parent.mkdir()
    python.touch()
    calls.clear()
    assert ci.main([]) == 0
    assert calls == checks


def test_current_stops_and_reports_failed_check(monkeypatch, capsys):
    def fail(python, module, *args):
        assert python == Path(sys.executable)
        assert module == "ruff"
        raise subprocess.CalledProcessError(7, module)

    monkeypatch.setattr(ci, "run", fail)
    assert ci.main(["--current"]) == 7
    assert "-m scripts.ci --current lint" in capsys.readouterr().err


def test_current_cannot_install_into_host():
    with pytest.raises(SystemExit) as result:
        ci.main(["--current", "setup"])
    assert result.value.code == 2


def test_numba_uses_both_versions_and_distinct_reports(monkeypatch):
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


def test_numba_rejects_wrong_interpreter(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(ci, "ROOT", tmp_path)
    python = tmp_path / ".venv-numba-3.12" / ci.VENV_PYTHON
    python.parent.mkdir(parents=True)
    python.touch()
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "3.15\n")
    assert ci.main(["numba"]) == 1
    assert "expected 3.12" in capsys.readouterr().err


def test_numba_reuses_environment_until_dependencies_change(tmp_path, monkeypatch):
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
