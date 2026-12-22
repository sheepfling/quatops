"""Export the expected operation matrix as CSV using only the standard library."""

from __future__ import annotations

import csv
import json
import sys
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, TextIO

from scripts import CATALOG


def unique_keys(pairs: Iterable[tuple[str, Any]]) -> dict[str, Any]:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate catalog key: {key}")
        result[key] = value
    return result


def load_catalog(path: Path = CATALOG) -> dict[str, Any]:
    catalog: dict[str, Any] = json.loads(
        path.read_text(encoding="utf-8"), object_pairs_hook=unique_keys
    )
    if catalog["schema_version"] != 1:
        raise ValueError("Unsupported operation catalog version")
    return catalog


def matrix(catalog: Mapping[str, Any]) -> Iterator[dict[str, Any]]:
    for module, backend in catalog["backends"].items():
        for name, operation in catalog["operations"].items():
            if backend["convention"] in operation["conventions"]:
                yield {
                    "operation": name,
                    "module": module,
                    **backend,
                    **{k: v for k, v in operation.items() if k != "conventions"},
                }


def rows(
    catalog: Mapping[str, Any], evidence: Mapping[tuple[str, str], Mapping[str, str]]
) -> Iterator[dict[str, Any]]:
    for row in matrix(catalog):
        calls = evidence.get((row["module"], row["operation"]), {})
        test = row["expected_test"]
        primary = calls.get(test, "")
        yield {
            **row,
            "status": "passed" if primary else "gap",
            "primary": primary,
            "other_calls": sorted(node for key, node in calls.items() if key != test),
        }


def write_csv(stream: TextIO, entries: Sequence[Mapping[str, Any]]) -> None:
    writer = csv.DictWriter(stream, fieldnames=list(entries[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(entries)


def write_report(report: Mapping[str, Any], output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    data = json.dumps(report, indent=2)
    (output / "coverage.json").write_text(data + "\n", encoding="utf-8")
    with (output / "coverage.csv").open("w", encoding="utf-8", newline="") as stream:
        write_csv(
            stream,
            [
                {**row, "other_calls": json.dumps(row["other_calls"])}
                for row in report["rows"]
            ],
        )
    for name in ("behaviors", "sola"):
        with (output / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
            write_csv(stream, report[name])


if __name__ == "__main__":
    write_csv(sys.stdout, list(matrix(load_catalog())))
