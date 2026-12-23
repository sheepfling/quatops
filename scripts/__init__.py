"""Checkout tools invoked with python -m scripts.<command> from the project root.

Only paths live here so exporting the catalogs needs no installed dependencies.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
CATALOG = DOCS / "operations.json"
REGISTRY = DOCS / "behavior_contracts.json"
SOLA_EQUATIONS = DOCS / "sola_equations.csv"
