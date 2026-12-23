"""Find canonical quaternion APIs as JSON or export the complete catalog as CSV."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, NamedTuple, TextIO

from scripts import CATALOG
from scripts.sola import references


class OperationKey(NamedTuple):
    module: str
    operation: str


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
                    **{k: v for k, v in operation.items() if k not in ("conventions", "search_terms")},
                }


def rows(
    catalog: Mapping[str, Any], evidence: Mapping[OperationKey, Mapping[str, str]]
) -> Iterator[dict[str, Any]]:
    for row in matrix(catalog):
        calls = evidence.get(OperationKey(row["module"], row["operation"]), {})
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


def _normalize(text: str) -> str:
    return " ".join(text.casefold().replace("_", " ").replace("-", " ").split())


def find_operations(
    catalog: Mapping[str, Any], query: str, filters: Mapping[str, str]
) -> list[dict[str, Any]]:
    """Prefer exact names, then task phrases and name fragments, then descriptions."""
    term = _normalize(query)
    operations = catalog["operations"]
    exact = term.replace(" ", "_")
    # Choose operations before filtering. An incompatible exact name must
    # never fall through to another operation in the requested convention.
    preferred: set[str] = set()
    related: set[str] = set()
    if exact in operations:
        preferred.add(exact)
    else:
        for name, operation in operations.items():
            if term in _normalize(name) or any(
                term == _normalize(phrase) for phrase in operation.get("search_terms", ())
            ):
                preferred.add(name)
            elif any(term in _normalize(operation[k]) for k in ("task", "rule", "category")):
                related.add(name)

    matches = [
        row
        for row in matrix(catalog)
        if row["path"] == "canonical"
        and (row["operation"] in preferred or row["operation"] in related)
        and all(row[k].lower() == value for k, value in filters.items())
    ]
    # Keep catalog order for ties and leave the evidence exports unchanged.
    representation_order = {"tuple": 0, "numpy": 1, "dataclass": 2, "namedtuple": 3}
    matches.sort(key=lambda row: (
        row["operation"] in related,
        row["convention"] != "Hamilton",
        representation_order[row["representation"]],
        row["axis"] == "first",
        row["order"] != ("wxyz" if row["convention"] == "Hamilton" else "xyzw"),
    ))
    return matches


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="With no options, export CSV including aliases. Filters return canonical JSON rows. An empty list means no match.",
    )
    parser.add_argument(
        "--find",
        metavar="TEXT",
        help='Search names or tasks such as "rotate a vector". '
        "Spaces, hyphens and underscores are interchangeable.",
    )
    parser.add_argument(
        "--references", action="store_true",
        help="Include Solà equation groups, provenance and expected tests with --find.",
    )
    catalog = load_catalog()
    fields = ("convention", "representation", "order", "axis")
    for field in fields:
        choices = sorted({b[field].lower() for b in catalog["backends"].values()})
        parser.add_argument(f"--{field}", type=str.lower, choices=choices)
    args = vars(parser.parse_args())
    query = args.pop("find")
    include_references = args.pop("references")
    if include_references and query is None:
        parser.error("--references requires --find")
    filters = {k: v for k, v in args.items() if v}
    if query is None and not filters:
        write_csv(sys.stdout, list(matrix(catalog)))
        return

    if query is not None and not _normalize(query):
        parser.error("--find needs a function name or task")
    matches = find_operations(catalog, query or "", filters)
    if include_references:
        index = references(catalog)
        for row in matches:
            row["sola"] = [
                {**group, "nodeid": f"{group['check']}[{row['module']}]"}
                for group in index.get(row["operation"], [])
            ]
    print(json.dumps(matches, indent=2))


if __name__ == "__main__":
    main()
