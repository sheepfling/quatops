"""Run core checks by default, repository docs, estimator builds or qualification."""

import argparse
import subprocess
import sys
from collections.abc import Sequence

from scripts import ROOT, run_core


def main(argv: Sequence[str]) -> int:
    """Dispatch each check to the project that owns its environment."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--package", choices=["quatops", "quatops-estimation"])
    if argv and argv[0] == "fusion":
        if sys.version_info < (3, 12):
            parser.error("sensor replay requires Python 3.12+")
        return subprocess.call(
            [sys.executable, "-m", "qualification.ci", *argv], cwd=ROOT
        )
    args, checks = parser.parse_known_args(argv)
    if "--help" in checks or "-h" in checks:
        print(
            "Repository documentation (Python 3.10+)\n"
            "  python -m scripts.ci docs\n"
            "Repository commands (Python 3.12+)\n"
            "  python -m scripts.ci --package quatops-estimation\n"
            "  python -m scripts.ci --package quatops-estimation quick\n"
            "  python -m scripts.ci --package quatops-estimation minimum\n"
            "  python -m scripts.ci all-packages\n"
            "  python -m scripts.ci qualification [quick]\n"
            "  python -m scripts.ci fusion --help\n"
            "Core commands (default, --package quatops)",
            flush=True,
        )
        return run_core("scripts.ci", ["--help"])
    if "docs" in checks:
        if args.package or checks != ["docs"]:
            parser.error("run docs separately from the repository root")
        if sys.version_info < (3, 10):
            parser.error("docs requires Python 3.10+ for mdrepo")
        return subprocess.call([sys.executable, "-m", "scripts._docs"], cwd=ROOT)
    if "all-packages" in checks:
        if args.package or checks != ["all-packages"]:
            parser.error("run all-packages separately")
        if sys.version_info < (3, 12):
            parser.error("all-packages requires Python 3.12+")
        return (
            main(["docs"])
            or run_core("scripts.ci", [])
            or main(["--package", "quatops-estimation"])
            or main(["qualification"])
        )
    module = "qualification.ci"
    if "qualification" in checks:
        if args.package or checks not in (
            ["qualification"],
            ["qualification", "quick"],
        ):
            parser.error("run qualification separately")
        action = checks[-1]
    elif args.package == "quatops-estimation":
        if checks and checks not in (["all"], ["quick"], ["minimum"]):
            parser.error("estimator checks are quick, minimum or all (isolated wheels)")
        module = "scripts._estimation"
        action = checks[0] if checks and checks != ["all"] else "wheels"
    else:
        return run_core("scripts.ci", checks)
    if sys.version_info < (3, 12):
        parser.error("estimation checks require Python 3.12+")
    return subprocess.call([sys.executable, "-m", module, action], cwd=ROOT)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
