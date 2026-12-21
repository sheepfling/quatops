"""Run QuatOps checks from the repository root. First use sets up .venv."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VENV = ROOT / ".venv"
PYTHON = VENV / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
CHECKS = {
    "lint": ("ruff", "check", "src", "tests", "scripts", "experiments"),
    "mypy": (
        "mypy",
        "tests/typing_tests/foundational_consumer.py",
        "tests/typing_tests/consumer.py",
        "tests/typing_tests/float32_consumer.py",
    ),
    "pyright": ("pyright", "--pythonpath"),
    "coverage": ("scripts.verify_core", "--require-complete"),
    "test": ("pytest", "-q"),
}


def run(python, *args):
    print(f"\n> {python} -m {' '.join(args)}", flush=True)
    subprocess.run([str(python), "-m", *args], cwd=ROOT, check=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "check",
        nargs="?",
        choices=["all", "setup", *CHECKS],
        default="all",
        help="Default: all checks. Use setup to install or refresh dependencies.",
    )
    parser.add_argument(
        "--current",
        action="store_true",
        help="Run with the current interpreter and preinstalled tools, as in CI.",
    )
    args = parser.parse_args(argv)
    if args.current and args.check == "setup":
        parser.error("setup installs only into the checkout's .venv")
    python = Path(sys.executable) if args.current else PYTHON
    checks = list(CHECKS) if args.check == "all" else [args.check]
    step = "setup"
    try:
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
