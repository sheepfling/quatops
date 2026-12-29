"""Keep downstream discovery examples usable outside the QuatOps checkout."""

from __future__ import annotations

import doctest
import re

from scripts import ROOT


def test_hamilton_quick_start() -> None:
    result = doctest.testfile(
        str(ROOT / "README.md"), module_relative=False, encoding="utf-8"
    )
    assert result.attempted > 0
    assert result.failed == 0


def test_agent_guide_quarter_turn() -> None:
    result = doctest.testfile(
        str(ROOT / "llms.txt"), module_relative=False, encoding="utf-8"
    )
    assert result.attempted > 0
    assert result.failed == 0


def test_project_links_target_source_files() -> None:
    """Check the linked revision locally, including files pending merge."""
    links = set()
    for name in ("README.md", "llms.txt", "pyproject.toml"):
        text = (ROOT / name).read_text(encoding="utf-8")
        links.update(
            re.findall(
                r'https://(?:github\.com/sheepfling/quatops/blob|'
                r'raw\.githubusercontent\.com/sheepfling/quatops)/main/packages/quatops/([^\s)"#]+)',
                text,
            )
        )
    assert {"llms.txt", "docs/API.md", "docs/operations.json"} <= links
    for path in links:
        assert (ROOT / path).is_file(), path
