"""Check repository Markdown with the pinned tools in a private environment."""

import subprocess

from scripts import ROOT
from scripts._environment import environment, run


def main() -> int:
    """Run both read-only checks and report failure from either tool."""
    python = environment(ROOT / ".venv-docs")
    run(
        python,
        "pip",
        "--disable-pip-version-check",
        "--require-virtualenv",
        "install",
        "--quiet",
        "-r",
        "requirements-markdown.txt",
    )
    rumdl = python.with_name(f"rumdl{python.suffix}")
    links = subprocess.call(
        [python, "-I", "-m", "mdrepo", "check", "--summary", "."], cwd=ROOT
    )
    markdown = subprocess.call([rumdl, "check", "--no-cache", "."], cwd=ROOT)
    return links or markdown


if __name__ == "__main__":
    raise SystemExit(main())
