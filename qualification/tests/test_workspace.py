"""Keep the repository commands aligned with the standalone projects."""

import json
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from scripts import CORE, ROOT, ci


@pytest.mark.parametrize(
    "args, module, arguments, expected_cwd",
    [
        ([], "scripts.ci", [], CORE),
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


@pytest.mark.parametrize("failure", [False, True])
def test_all_packages(monkeypatch: pytest.MonkeyPatch, failure: bool) -> None:
    calls: list[list[str]] = []

    def record(command: list[str], *, cwd: Path) -> int:
        calls.append(command[2:])
        return 7 if failure and len(calls) == 2 else 0

    monkeypatch.setattr(subprocess, "call", record)
    assert ci.main(["all-packages"]) == (7 if failure else 0)
    expected = [["scripts.ci"], ["scripts._estimation", "wheels"]]
    if not failure:
        expected.append(["qualification.ci", "qualification"])
    assert calls == expected
