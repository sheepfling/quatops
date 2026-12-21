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
