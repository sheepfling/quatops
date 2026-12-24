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
    print(f"\n> {python} -m {' '.join(args)}", file=sys.stderr, flush=True)
    subprocess.run(
        [python, "-m", *args],
        cwd=ROOT,
        check=True,
        stdout=sys.stderr if args[0] == "pip" else None,
    )


def _environment(directory: Path) -> Path:
    python = directory / VENV_PYTHON
    if not python.exists():
        EnvBuilder(with_pip=True).create(directory)
    return python


def _examples(python: Path, directory: Path) -> None:
    # The README is a sequence of examples. Preserve its line numbers in tracebacks.
    readme = ESTIMATOR / "README.md"
    lines = readme.read_text(encoding="utf-8").splitlines()
    code: list[str] = []
    inside = False
    count = 0
    for line in lines:
        if line == "```python":
            inside = True
            count += 1
        elif line == "```":
            inside = False
        code.append(line if inside and line != "```python" else "")
    if inside or not count:
        raise ValueError("expected complete Python examples in estimator README")
    example = directory / "readme_examples.py"
    example.write_text("\n".join(code), encoding="utf-8")
    subprocess.run([python, "-I", example], cwd=directory, check=True)
    print(f"Passed {count} estimator README examples", flush=True)


def _estimator_checks(python: Path) -> None:
    subprocess.run([python, "-I", ROOT / "qualification/navigation.py"], check=True)
    run(python, "ruff", "check", str(ESTIMATOR / "src"), str(ESTIMATOR / "tests"))
    run(python, "pyright", "--project", str(ESTIMATOR), "--pythonpath", str(python))
    run(python, "pytest", "-q", str(ESTIMATOR / "tests"))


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
    _examples(python, directory)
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
    _estimator_checks(python)


def _setup() -> Path:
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
        "pyright[nodejs]==1.1.414",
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
    elif sys.argv[1] in ("quick", "fusion"):
        python = ROOT / ".venv-qualification" / VENV_PYTHON
        if not (
            python.parent / ("pyright.exe" if os.name == "nt" else "pyright")
        ).is_file():
            python = _setup()
        if sys.argv[1] == "fusion":
            raise SystemExit(
                subprocess.call(
                    [python, "-m", "qualification.fusion", *sys.argv[2:]], cwd=ROOT
                )
            )
        _estimator_checks(python)
        with TemporaryDirectory() as temp:
            _examples(python, Path(temp))
        _qualification(python)
    else:
        with TemporaryDirectory() as temp:
            _wheels(Path(temp))
