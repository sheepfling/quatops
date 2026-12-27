"""Shared environment setup for the Python 3.12 checkout commands."""

import os
import subprocess
import sys
from pathlib import Path
from venv import EnvBuilder

from scripts import ROOT

VENV_PYTHON = "Scripts/python.exe" if os.name == "nt" else "bin/python"

ESTIMATOR = ROOT / "packages/quatops-estimation"


def run(python: Path, *args: str) -> None:
    print(f"\n> {python} -m {' '.join(args)}", file=sys.stderr, flush=True)
    subprocess.run(
        [python, "-m", *args],
        cwd=ROOT,
        check=True,
        stdout=sys.stderr if args[0] == "pip" else None,
    )


def environment(directory: Path) -> Path:
    python = directory / VENV_PYTHON
    if not python.exists():
        EnvBuilder(with_pip=True).create(directory)
    return python
