"""Run the core oracles and write JSON and CSV coverage reports."""

import argparse
import platform
from collections.abc import Iterable
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from types import ModuleType
from typing import Optional

import pytest

from scripts import REGISTRY, sola
from scripts.behavior_contracts import Case, cases, results
from scripts.core_catalog import OperationKey, load_catalog, rows, write_report
from tests import oracle_support


class Evidence:
    """Credit successful public calls only after the test has passed."""

    def __init__(self, expected: Iterable[Case]) -> None:
        self.reports: dict[str, dict[str, pytest.TestReport]] = {case["nodeid"]: {} for case in expected}
        self.pending: set[OperationKey] = set()
        self.passed: dict[OperationKey, dict[str, str]] = {}

    def pytest_runtest_setup(self, item: pytest.Item) -> None:
        self.pending.clear()

    def pytest_runtest_logreport(self, report: pytest.TestReport) -> None:
        if report.nodeid in self.reports:
            self.reports[report.nodeid][report.when] = report
        if report.when == "call" and report.passed:
            test = report.nodeid.split("[", 1)[0]
            for pair in self.pending:
                self.passed.setdefault(pair, {})[test] = report.nodeid


class ObservedBackend(ModuleType):
    """Proxy an oracle backend and track successful operation calls."""

    def __init__(self, module: ModuleType, evidence: Evidence) -> None:
        super().__init__(module.__name__)
        self.module = module
        self.evidence = evidence

    def __getattr__(self, name: str) -> object:
        operation = getattr(self.module, name)
        if not callable(operation) or not name.islower():
            return operation

        def record(*args: object, **kwargs: object) -> object:
            value = operation(*args, **kwargs)
            self.evidence.pending.add(OperationKey(self.module.__name__, name))
            return value

        return record


def dependency_version(package: str) -> Optional[str]:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("build/core-coverage"))
    parser.add_argument(
        "--require-complete",
        action="store_true",
        help="Also fail on unreviewed operations",
    )
    args = parser.parse_args()
    catalog = load_catalog()
    registry = load_catalog(REGISTRY)
    expected = list(cases(catalog, registry))
    unreviewed = sorted(catalog["operations"].keys() - registry["reviewed"].keys())
    evidence = Evidence(expected)
    original = oracle_support.BACKENDS
    # Oracle parametrization captures BACKENDS at collection time.
    oracle_support.BACKENDS = tuple(
        backend._replace(module=ObservedBackend(backend.module, evidence))
        for backend in original
    )
    try:
        result = pytest.main(
            [
                "-q",
                "tests/test_operation_catalog.py",
                "tests/test_behavior_registry.py",
                *sorted({case["nodeid"].split("::")[0] for case in expected}),
                "tests/test_oracle_edge_contracts.py",
                "tests/test_sola_oracle.py",
                *sorted(
                    {
                        op["expected_test"].split("::")[0]
                        for op in catalog["operations"].values()
                    }
                ),
            ],
            plugins=[evidence],
        )
    finally:
        oracle_support.BACKENDS = original
    entries = list(rows(catalog, evidence.passed))
    gaps = [row for row in entries if row["status"] == "gap"]
    behaviors = list(results(expected, evidence.reports))
    missing = [item for item in behaviors if item["status"] != "passed"]
    links = list(sola.results(catalog, entries))
    unmatched = [row for row in links if row["status"] == "gap"]
    dependencies = {
        package: dependency_version(package)
        for package in ("numpy", "numpy-quaternion", "scipy", "pytest", "numba")
    }
    exit_code = int(result) or int(
        bool(
            gaps
            or missing
            or unmatched
            or not links
            or (args.require_complete and unreviewed)
        )
        or not entries
    )
    report = {
        "dependencies": dependencies,
        "verification_exit": exit_code,
        "unreviewed": unreviewed,
        "behaviors": behaviors,
        "utc": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "pytest_exit": int(result),
        "rows": entries,
        "sola": links,
    }
    write_report(report, args.output)
    print(
        f"Python {report['python']} | NumPy {dependencies['numpy']} | Numba {dependencies['numba']}"
    )
    for route in ("numba", "fallback"):
        probes = [b for b in behaviors if b["batch_size"] and b["route"] == route]
        passed = sum(b["status"] == "passed" for b in probes)
        print(f"{passed}/{len(probes)} {route} dispatch cases passed")
    for row in gaps[:20]:
        print(f"Missing primary evidence: {row['module']}.{row['operation']}")
    print(f"{len(entries) - len(gaps)}/{len(entries)} pairs with primary evidence")
    for row in unmatched[:20]:
        print(
            f"Missing Solà evidence: {row['first']} {row['operation']} {row['nodeid']}"
        )
    print(
        f"{len(links) - len(unmatched)}/{len(links)} Solà identity links with evidence"
    )
    for item in missing[:20]:
        print(f"{item['status']}: {item['nodeid']}")
    print(f"{len(behaviors) - len(missing)}/{len(behaviors)} behavior cases passed")
    print(
        f"{len(unreviewed)} operations awaiting behavioral review (see coverage.json)"
    )
    if unreviewed:
        print(", ".join(unreviewed))
    print(
        f"Reports in {args.output.resolve()} (coverage.json, coverage.csv, behaviors.csv, sola.csv)"
    )
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
