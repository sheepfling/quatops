"""Build and test both distributions or run the external IMU study tests."""

import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from venv import EnvBuilder

from scripts import CORE, ROOT

VENV_PYTHON = "Scripts/python.exe" if os.name == "nt" else "bin/python"

ESTIMATOR = ROOT / "packages/quatops-estimation"


def run(python: Path, *args: str) -> None:
    print(f"\n> {python} -m {' '.join(args)}", flush=True)
    subprocess.run([python, "-m", *args], cwd=ROOT, check=True)


def _environment(directory: Path) -> Path:
    python = directory / VENV_PYTHON
    if not python.exists():
        EnvBuilder(with_pip=True).create(directory)
    return python


def _wheels(directory: Path) -> None:
    python = _environment(directory / "env")
    run(python, "pip", "install", "build")
    for project in (CORE, ESTIMATOR):
        run(python, "build", "--outdir", str(directory), str(project))
    (core,) = directory.glob("quatops-[0-9]*.whl")
    (estimator,) = directory.glob("quatops_estimation-*.whl")
    run(python, "pip", "install", str(core))
    smoke = ROOT / "qualification/check_install.py"
    subprocess.run([python, "-I", smoke, "quatops"], cwd=directory, check=True)
    run(python, "pip", "install", str(estimator))
    subprocess.run(
        [python, "-I", smoke, "quatops-estimation"], cwd=directory, check=True
    )
    subprocess.run(
        [python, "-I", ROOT / "qualification/demo.py"], cwd=directory, check=True
    )
    run(
        python,
        "pip",
        "install",
        f"{estimator}[test,performance]",
        "ruff",
        "pyright[nodejs]==1.1.414",
        "scipy-stubs",
    )
    run(python, "pip", "check")
    run(python, "ruff", "check", str(ESTIMATOR / "src"), str(ESTIMATOR / "tests"))
    run(python, "pyright", "--project", str(ESTIMATOR), "--pythonpath", str(python))
    run(python, "pytest", "-q", str(ESTIMATOR / "tests"))


def _qualification() -> None:
    python = _environment(ROOT / ".venv-qualification")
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
        _qualification()
    else:
        with TemporaryDirectory() as temp:
            _wheels(Path(temp))
