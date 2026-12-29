"""Check the estimator independently of the simulation suite."""

import os
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts import CORE, ROOT
from scripts._environment import ESTIMATOR, environment, run


def _examples(python: Path, directory: Path) -> None:
    # Each track starts in a new interpreter, just as in the reader instructions.
    readme = (ESTIMATOR / "README.md").read_text(encoding="utf-8")
    seen: set[str] = set()
    count = 0
    for track in readme.split("### "):
        chapters = re.findall(r"^1\. \[.*?\]\((docs/[^)]+\.md)\)", track, re.MULTILINE)
        if not chapters:
            continue
        snippets: list[str] = []
        for chapter in chapters:
            if chapter in seen:
                raise ValueError(f"duplicate chapter {chapter}")
            seen.add(chapter)
            text = (ESTIMATOR / chapter).read_text(encoding="utf-8")
            blocks = re.findall(
                r"^```python\n(.*?)^```$", text, re.MULTILINE | re.DOTALL
            )
            if not blocks or len(blocks) != text.count("```python"):
                raise ValueError(f"expected complete Python examples in {chapter}")
            snippets.extend(blocks)
        example = directory / Path(chapters[0]).with_suffix(".py").name
        example.write_text("\n".join(snippets), encoding="utf-8")
        subprocess.run([python, "-I", example], cwd=directory, check=True)
        count += len(snippets)
    for page in (ESTIMATOR / "docs").glob("*.md"):
        if page.relative_to(
            ESTIMATOR
        ).as_posix() not in seen and "```python" in page.read_text(encoding="utf-8"):
            raise ValueError(f"unlisted example page {page}")
    if not count:
        raise ValueError("no walkthroughs found")
    print(f"Passed {count} estimator guide examples", flush=True)


def _estimator_checks(python: Path) -> None:
    subprocess.run([python, "-I", ESTIMATOR / "examples/navigation.py"], check=True)
    run(python, "ruff", "check", str(ESTIMATOR / "src"), str(ESTIMATOR / "tests"))
    run(python, "pyright", "--project", str(ESTIMATOR), "--pythonpath", str(python))
    run(python, "pytest", "-q", str(ESTIMATOR / "tests"))


def _wheels(directory: Path, *, minimum: bool) -> None:
    python = environment(directory / "env")
    run(python, "pip", "install", "build")
    if minimum:
        with (ESTIMATOR / "pyproject.toml").open("rb") as stream:
            dependencies = tomllib.load(stream)["project"]["dependencies"]
        (floor,) = [
            dep.removeprefix("quatops>=")
            for dep in dependencies
            if dep.startswith("quatops>=")
        ]
        core = f"quatops=={floor}"
    else:
        run(python, "build", "--outdir", str(directory), str(CORE))
        (wheel,) = directory.glob("quatops-[0-9]*.whl")
        core = str(wheel)
    run(python, "build", "--outdir", str(directory), str(ESTIMATOR))
    (estimator,) = directory.glob("quatops_estimation-*.whl")
    run(python, "pip", "install", core)
    smoke = ROOT / "scripts/_check_install.py"
    subprocess.run([python, "-I", smoke, "quatops"], cwd=directory, check=True)
    run(python, "pip", "install", str(estimator))
    _examples(python, directory)
    subprocess.run(
        [python, "-I", smoke, "quatops-estimation"], cwd=directory, check=True
    )
    subprocess.run(
        [python, "-I", ESTIMATOR / "examples/demo.py"], cwd=directory, check=True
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
    python = environment(ESTIMATOR / ".venv")
    if (python.parent / ("pyright.exe" if os.name == "nt" else "pyright")).is_file():
        return python
    run(
        python,
        "pip",
        "install",
        "-e",
        str(CORE),
        "-e",
        f"{ESTIMATOR}[test,performance]",
        "ruff",
        "pyright[nodejs]==1.1.414",
        "scipy-stubs",
    )
    run(python, "pip", "check")
    return python


if __name__ == "__main__":
    with TemporaryDirectory() as temp:
        if sys.argv[1] == "quick":
            python = _setup()
            _estimator_checks(python)
            _examples(python, Path(temp))
        else:
            _wheels(Path(temp), minimum=sys.argv[1] == "minimum")
