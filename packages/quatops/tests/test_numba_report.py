"""Cross-check the checkout-only Numba report against the core registry."""

from __future__ import annotations

from importlib.util import find_spec

import pytest

from experiments.numba_coverage import (
    _api_catalog,
    _api_catalog_complete,
    collect_numba_coverage,
)
from scripts import REGISTRY
from scripts.behavior_contracts import cases
from scripts.core_catalog import load_catalog

NUMBA_AVAILABLE = find_spec("numba") is not None


def test_numba_api_catalog_covers_every_public_numpy_and_engine_export() -> None:
    catalog = _api_catalog()
    categorized = [
        name
        for routes in catalog.values()
        for names in routes.values()
        for name in names
    ]

    assert _api_catalog_complete()
    assert len(categorized) == len(set(categorized))
    # The experiment groups names across layouts. The registry narrows
    # each one to the exact orders and workloads that dispatch.
    accelerated = {
        name
        for group in ("numba", "composed")
        for names in catalog[group].values()
        for name in names
    }
    assert accelerated == {
        row["operation"]
        for row in cases(load_catalog(), load_catalog(REGISTRY))
        if row["batch_size"] and row["route"] == "numba"
    }


@pytest.mark.skipif(not NUMBA_AVAILABLE, reason="Numba is an optional dependency")
def test_numba_coverage_report_confirms_compiled_signatures() -> None:
    report = collect_numba_coverage()
    uncompiled = [
        f"{kernel['name']} ({kernel['state']})"
        for kernel in report["kernels"]
        if kernel["state"] != "compiled"
    ]
    assert report["complete"], f"Numba dispatchers are not compiled: {uncompiled}"
    assert report["summary"]["compiled"] == report["summary"]["total"]
    assert report["summary"]["total"] == len(report["kernels"])
