"""Repository commands shared across the two distributions."""

import subprocess
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CORE = ROOT / "packages/quatops"


def run_core(module: str, args: Sequence[str]) -> int:
    """Keep core catalog paths and pytest node IDs relative to the project."""
    flags = ["-S"] if sys.flags.no_site else []
    return subprocess.call([sys.executable, *flags, "-m", module, *args], cwd=CORE)
