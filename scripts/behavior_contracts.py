"""Run the core behavior_contracts query from the repository root."""

import sys

from scripts import run_core

if __name__ == "__main__":
    raise SystemExit(run_core("scripts.behavior_contracts", sys.argv[1:]))
