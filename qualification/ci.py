"""Run external sensor studies and simulation checks."""

import subprocess
import sys
from pathlib import Path

from scripts import CORE, ROOT
from scripts._environment import ESTIMATOR, VENV_PYTHON, environment, run


def _setup() -> Path:
    python = environment(ROOT / ".venv-qualification")
    run(
        python,
        "pip",
        "install",
        "-e",
        str(CORE),
        "-e",
        f"{ESTIMATOR}[test,performance]",
        "-r",
        "qualification/requirements.txt",
        "ruff",
        "mypy",
        "scipy-stubs",
    )
    run(python, "pip", "check")
    return python


def _qualification(python: Path) -> None:
    run(python, "ruff", "check", "qualification", "scripts")
    run(
        python,
        "mypy",
        "--follow-untyped-imports",
        "--disallow-untyped-defs",
        "qualification",
        "scripts",
    )
    run(python, "pytest", "-q", "qualification/tests")


if __name__ == "__main__":
    if sys.argv[1] == "qualification":
        _qualification(_setup())
    else:
        python = ROOT / ".venv-qualification" / VENV_PYTHON
        if not python.exists():
            python = _setup()
        if sys.argv[1] == "fusion":
            raise SystemExit(
                subprocess.call(
                    [python, "-m", "qualification.fusion", *sys.argv[2:]], cwd=ROOT
                )
            )
        _qualification(python)
