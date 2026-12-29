"""Keep the repository commands aligned with the standalone projects."""

import json
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from scripts import CORE, ROOT, _docs, ci
from scripts._environment import VENV_PYTHON


@pytest.mark.parametrize(
    "args, module, arguments, expected_cwd",
    [
        ([], "scripts.ci", [], CORE),
        (["docs"], "scripts._docs", [], ROOT),
        (["--package", "quatops", "test"], "scripts.ci", ["test"], CORE),
        (["--package", "quatops-estimation"], "scripts._estimation", ["wheels"], ROOT),
        (
            ["--package", "quatops-estimation", "quick"],
            "scripts._estimation",
            ["quick"],
            ROOT,
        ),
        (
            ["--package", "quatops-estimation", "minimum"],
            "scripts._estimation",
            ["minimum"],
            ROOT,
        ),
        (["fusion", "--help"], "qualification.ci", ["fusion", "--help"], ROOT),
        (["qualification", "quick"], "qualification.ci", ["quick"], ROOT),
        (["qualification"], "qualification.ci", ["qualification"], ROOT),
    ],
)
def test_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    args: list[str],
    module: str,
    arguments: list[str],
    expected_cwd: Path,
) -> None:

    def check(command: list[str], *, cwd: Path) -> int:
        assert command == [sys.executable, "-m", module, *arguments]
        assert cwd == expected_cwd
        return 7

    monkeypatch.setattr(subprocess, "call", check)
    assert ci.main(args) == 7


@pytest.mark.parametrize("args", [["docs", "test"], ["--package", "quatops", "docs"]])
def test_docs_is_repository_wide(args: list[str]) -> None:
    with pytest.raises(SystemExit) as error:
        ci.main(args)
    assert error.value.code == 2


@pytest.mark.parametrize("mdrepo, rumdl", [(0, 0), (1, 0), (0, 2), (1, 2)])
def test_both_markdown_checks_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mdrepo: int, rumdl: int
) -> None:
    """Run both tools from the private environment even after a finding."""
    python = tmp_path / VENV_PYTHON
    calls: list[list[str]] = []

    def check(command: list[str | Path], *, cwd: Path) -> int:
        assert cwd == ROOT
        calls.append([str(arg) for arg in command])
        return mdrepo if command[0] == python else rumdl

    monkeypatch.setattr(_docs, "environment", lambda directory: python)
    monkeypatch.setattr(_docs, "run", lambda *args: None)
    monkeypatch.setattr(subprocess, "call", check)
    assert _docs.main() == (mdrepo or rumdl)
    assert calls == [
        [str(python), "-I", "-m", "mdrepo", "check", "--summary", "."],
        [str(python.with_name(f"rumdl{python.suffix}")), "check", "--no-cache", "."],
    ]


def test_core_floor_matches_matrix() -> None:
    with (CORE / "pyproject.toml").open("rb") as stream:
        minimum = tomllib.load(stream)["project"]["requires-python"].removeprefix(">=")
    workflow = (ROOT / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert f'python-version: ["{minimum}",' in workflow


def test_catalog_from_repository_root() -> None:
    query = [sys.executable, "-S", "-m", "scripts.core_catalog", "--find", "multiply"]
    expected = subprocess.check_output(query, cwd=CORE)
    assert b'"multiply"' in expected
    assert subprocess.check_output(query, cwd=ROOT) == expected


def test_trial_cli_json_and_conflicting_options() -> None:
    command = [
        sys.executable,
        "-m",
        "qualification.fusion",
        "--scenario",
        "fault",
        "--method",
        "imm",
        "--seed",
        "47",
        "--trial",
        "7",
    ]
    report = json.loads(subprocess.check_output(command, cwd=ROOT))
    assert report["first_trial"] == 7 and report["trials"] == 1
    (row,) = report["results"]
    assert row["scenario"] == "fault" and row["method"] == "imm"
    assert row["worst_position"]["trial"] == 7
    assert len(row["trace"]) == 20
    for flag in (["--trials", "2"], ["--stress"]):
        result = subprocess.run(
            [*command, *flag], cwd=ROOT, capture_output=True, check=False
        )
        assert result.returncode == 2 and not result.stdout


@pytest.mark.parametrize("fail_at", [None, "scripts._docs", "scripts._estimation"])
def test_all_packages(monkeypatch: pytest.MonkeyPatch, fail_at: str | None) -> None:
    calls: list[list[str]] = []

    def record(command: list[str], *, cwd: Path) -> int:
        calls.append(command[2:])
        return 7 if command[2] == fail_at else 0

    monkeypatch.setattr(subprocess, "call", record)
    assert ci.main(["all-packages"]) == (7 if fail_at else 0)
    expected = [["scripts._docs"]]
    if fail_at != "scripts._docs":
        expected.extend([["scripts.ci"], ["scripts._estimation", "wheels"]])
    if fail_at is None:
        expected.append(["qualification.ci", "qualification"])
    assert calls == expected
