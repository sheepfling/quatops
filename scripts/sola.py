"""Join public Solà equation groups to measured backend calls, offline."""

import csv
import re

from scripts.core_catalog import ROOT

SOURCE = ROOT / "docs" / "sola_equations.csv"


def groups(catalog, path=SOURCE):
    next_number = 1
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            first, last = int(row["first"]), int(row["last"])
            operations = row["operations"].split()
            check = row["check"]
            if row["kind"] == "related":
                valid = operations and check == "primary"
            elif row["kind"] == "identity":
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
                and None not in row
                and row["scope"]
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


def results(catalog, entries):
    by_operation = {}
    for entry in entries:
        by_operation.setdefault(entry["operation"], []).append(entry)
    for group in groups(catalog):
        for operation in group["operations"].split():
            for entry in by_operation[operation]:
                test = group["check"]
                if test == "primary":
                    test = entry["expected_test"]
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
