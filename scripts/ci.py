"""Run QuatOps checks from the repository root. First use sets up .venv."""

import argparse
import os
import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Optional, Union

from scripts import ROOT

VENV = ROOT / ".venv"
VENV_PYTHON = "Scripts/python.exe" if os.name == "nt" else "bin/python"
PYTHON = VENV / VENV_PYTHON
NUMBA_VERSIONS = ("3.12", "3.15")
# Source distributions omit experimental reports and their tests.
LINT_PATHS = ["src", "tests", "scripts"]
if (ROOT / "experiments").is_dir():
    LINT_PATHS.append("experiments")
CHECKS = {
    "lint": ("ruff", "check", *LINT_PATHS),
    "mypy": (
        "mypy",
        "src/quatops",
        "scripts",
        "tests/typing_tests/numpy_consumer.py",
        "tests/typing_tests/foundational_consumer.py",
        "tests/typing_tests/consumer.py",
        "tests/typing_tests/float32_consumer.py",
    ),
    "pyright": ("pyright", "--pythonpath"),
    "coverage": ("scripts.verify_core", "--require-complete"),
    "test": ("pytest", "-q"),
}


def run(python: Union[str, Path], *args: str) -> None:
    print(f"\n> {python} -m {' '.join(args)}", flush=True)
    subprocess.run([str(python), "-m", *args], cwd=ROOT, check=True)


def numba_python(version: str) -> Path:
    """Reuse only an environment built for the requested Python minor."""
    env = ROOT / f".venv-numba-{version}"
    python = env / VENV_PYTHON
    ready = env / ".installed"
    creating = not python.is_file()
    if creating:
        launcher = ["py", f"-{version}"] if os.name == "nt" else [f"python{version}"]
        print(f"Creating {env.name} with {' '.join(launcher)}", flush=True)
        subprocess.run([*launcher, "-m", "venv", str(env)], cwd=ROOT, check=True)
    actual = subprocess.check_output(
        [str(python), "-c", "import sys; print('%d.%d' % sys.version_info[:2])"],
        text=True,
    ).strip()
    if actual != version:
        raise OSError(
            f"{env} uses Python {actual}, expected {version}. Move it aside and retry."
        )
    project = (ROOT / "pyproject.toml").read_bytes()
    if creating or not ready.exists() or ready.read_bytes() != project:
        run(python, "pip", "--require-virtualenv", "install", "-e", ".[dev]")
        ready.write_bytes(project)
    return python


def check_numba() -> None:
    suites = sorted(
        path.relative_to(ROOT).as_posix() for path in ROOT.glob("tests/test_numba_*.py")
    )
    for version in NUMBA_VERSIONS:
        print(f"\nChecking Numba on Python {version}", flush=True)
        python = numba_python(version)
        run(python, *CHECKS["coverage"], "--output", f"build/numba/{version}")
        run(python, "pytest", "-q", *suites)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "check",
        nargs="?",
        choices=["all", "setup", "numba", "qualification", *CHECKS],
        default="all",
        help="Default: routine checks. Use numba for Python 3.12 and 3.15, setup to refresh .venv.",
    )
    parser.add_argument(
        "--current",
        action="store_true",
        help="Run with the current interpreter and preinstalled tools, as in CI.",
    )
    parser.add_argument(
        "--package", choices=["quatops", "quatops-estimation"],
        help="Default: quatops. Estimation builds and tests isolated wheels.",
    )
    args = parser.parse_args(argv)
    if args.package == "quatops-estimation" or args.check == "qualification":
        if args.current or args.check not in ("all", "qualification") or (
            args.check == "qualification" and args.package is not None
        ):
            parser.error("use --package quatops-estimation or qualification separately")
        if not (ROOT / "qualification/ci.py").exists():
            parser.error("estimation checks require the full repository checkout")
        if sys.version_info < (3, 12):
            parser.error("estimation checks require Python 3.12+")
        return subprocess.call(
            [sys.executable, "-m", "qualification.ci", args.check], cwd=ROOT
        )
    if args.current and args.check == "setup":
        parser.error("setup installs only into the checkout's .venv")
    if args.current and args.check == "numba":
        parser.error("numba manages its own Python 3.12 and 3.15 environments")
    python = Path(sys.executable) if args.current else PYTHON
    checks = list(CHECKS) if args.check == "all" else [args.check]
    step = "setup"
    try:
        if args.check == "numba":
            step = "numba"
            check_numba()
            print("\nPASS  Numba on Python " + " and ".join(NUMBA_VERSIONS))
            return 0
        if not args.current and (args.check == "setup" or not python.is_file()):
            if not python.is_file():
                run(sys.executable, "venv", str(VENV))
            # Older Python 3.9 installations bundle pip without PEP 660.
            run(python, "pip", "--require-virtualenv", "install", "pip>=21.3")
            run(
                python,
                "pip",
                "--require-virtualenv",
                "install",
                "-e",
                ".[dev,typecheck]",
            )
            if args.check == "setup":
                return 0
        for step in checks:
            command = CHECKS[step]
            if step == "pyright":
                command = (*command, str(python))
            run(python, *command)
    except (OSError, subprocess.CalledProcessError) as exc:
        reason = (
            f"exit {exc.returncode}"
            if isinstance(exc, subprocess.CalledProcessError)
            else str(exc)
        )
        print(f"\nFAILED {step} ({reason})", file=sys.stderr)
        flag = " --current" if args.current else ""
        print(
            f'Retry with "{sys.executable}" -m scripts.ci{flag} {step}', file=sys.stderr
        )
        return exc.returncode if isinstance(exc, subprocess.CalledProcessError) else 1
    print(f"\nPASS  {', '.join(checks)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
