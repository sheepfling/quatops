"""Run the core core_catalog query from the repository root."""

import sys

from scripts import run_core

if __name__ == "__main__":
    raise SystemExit(run_core("scripts.core_catalog", sys.argv[1:]))
