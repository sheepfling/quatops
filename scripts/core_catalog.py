"""Export the expected operation matrix as CSV using only the standard library."""

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "docs" / "operations.json"


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate catalog key: {key}")
        result[key] = value
    return result


def load_catalog(path=CATALOG):
    catalog = json.loads(
        path.read_text(encoding="utf-8"), object_pairs_hook=unique_keys
    )
    if catalog["schema_version"] != 1:
        raise ValueError("Unsupported operation catalog version")
    return catalog


def matrix(catalog):
    for module, backend in catalog["backends"].items():
        for name, operation in catalog["operations"].items():
            if backend["convention"] in operation["conventions"]:
                yield {
                    "operation": name,
                    "module": module,
                    **backend,
                    **{k: v for k, v in operation.items() if k != "conventions"},
                }


def rows(catalog, evidence):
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


def write_csv(stream, entries):
    writer = csv.DictWriter(stream, fieldnames=list(entries[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(entries)


def write_report(report, output):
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
    with (output / "behaviors.csv").open("w", encoding="utf-8", newline="") as stream:
        write_csv(stream, report["behaviors"])
    template = Path(__file__).with_name("core_catalog.html").read_text(encoding="utf-8")
    (output / "index.html").write_text(
        template.replace("__DATA__", data.replace("<", r"\u003c")), encoding="utf-8"
    )


if __name__ == "__main__":
    write_csv(sys.stdout, list(matrix(load_catalog())))
