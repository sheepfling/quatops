"""Join public Solà equation groups to measured backend calls, offline."""

from __future__ import annotations

import csv
import re
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any

from scripts import SOLA_EQUATIONS


def groups(
    catalog: Mapping[str, Any], path: Path = SOLA_EQUATIONS
) -> Iterator[dict[str, str]]:
    """Validate inclusive ranges and test bindings before expanding backends."""
    next_number = 1
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != [
            "first", "last", "section", "page", "kind", "operations", "check", "scope",
            "derivation", "quatops_note",
        ]:
            raise ValueError(f"Invalid Solà columns: {reader.fieldnames}")
        for row in reader:
            if None in row or None in row.values() or not all(
                row[key].isascii() and row[key].isdecimal()
                for key in ("first", "last", "page")
            ):
                raise ValueError(f"Invalid Solà row at line {reader.line_num}")
            first, last = int(row["first"]), int(row["last"])
            operations = row["operations"].split()
            check = row["check"]
            if row["kind"] == "identity":
                valid = operations and re.fullmatch(
                    r"tests/test_\w+_oracle\.py::test_sola_\w+", check
                )
            else:
                valid = (
                    row["kind"] in {"context", "candidate"}
                    and not operations
                    and not check
                )
            if not (
                valid
                and row["scope"].strip()
                and first == next_number
                and first <= last <= 229
                and 1 <= int(row["page"]) <= 52
                and re.fullmatch(r"[1-4](?:\.\d+)*", row["section"])
                and len(operations) == len(set(operations))
                and set(operations) <= catalog["operations"].keys()
            ):
                raise ValueError(f"Invalid Solà mapping at {next_number}: {row}")
            next_number = last + 1
            yield row
    if next_number != 230:
        raise ValueError(f"Missing Solà equations starting at {next_number}")


def references(catalog: Mapping[str, Any]) -> dict[str, list[dict[str, str]]]:
    """Index intended evidence without loading a backend or reading test results."""
    index: dict[str, list[dict[str, str]]] = {}
    for group in groups(catalog):
        for operation in group["operations"].split():
            index.setdefault(operation, []).append({
                **group,
                "source": "Solà (2017), arXiv:1711.02508v1",
                "url": f"https://arxiv.org/pdf/1711.02508v1#page={group['page']}",
            })
    return index


def results(
    catalog: Mapping[str, Any], entries: Iterable[Mapping[str, Any]]
) -> Iterator[dict[str, str]]:
    """Credit only the mapped test invocation for this operation and backend."""
    by_operation: dict[str, list[Mapping[str, Any]]] = {}
    for entry in entries:
        by_operation.setdefault(entry["operation"], []).append(entry)
    for group in groups(catalog):
        for operation in group["operations"].split():
            for entry in by_operation[operation]:
                test = group["check"]
                node = f"{test}[{entry['module']}]"
                passed = node == entry["primary"] or node in entry["other_calls"]
                yield {
                    **group,
                    "operation": operation,
                    "module": entry["module"],
                    **catalog["backends"][entry["module"]],
                    "nodeid": node,
                    "status": "passed" if passed else "gap",
                }
