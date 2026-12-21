"""Compare two local Git revisions in isolated processes. See VERIFICATION.md."""

import argparse
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
import timeit
from importlib.metadata import version
from pathlib import Path

REPETITIONS = 5
SCALAR_CALLS = 5000
BATCH_CALLS = 300


def measure():
    start = time.perf_counter_ns()
    from quatops.python import hamilton as scalar

    imported = time.perf_counter_ns()
    from quatops.numpy.hamilton import wxyz as batch

    ready = time.perf_counter_ns()
    import numpy as np

    from quatops import _numpy

    source = Path(os.environ["PYTHONPATH"])
    for module in (scalar, batch):
        if not Path(module.__file__).resolve().is_relative_to(source):
            raise RuntimeError("Benchmark imported a different checkout")
    assert "scripts.behavior_contracts" not in sys.modules
    q, v = (1.0, 2.0, 3.0, 4.0), (1.0, 2.0, 3.0)
    timings = {"scalar_import": imported - start, "numpy_import": ready - imported}
    calls = {
        "scalar_rotate": (lambda: scalar.rotate(q, v), SCALAR_CALLS),
        "scalar_multiply": (lambda: scalar.multiply(q, q), SCALAR_CALLS),
    }
    for n in (32, 128, 4096):
        a, b = np.tile(q, (n, 1)), np.tile(v, (n, 1))
        calls[f"rotate_{n}"] = (lambda a=a, b=b: batch.rotate(a, b), BATCH_CALLS)
    for name, (fn, repeat) in calls.items():
        start = time.perf_counter_ns()
        value = fn()
        if name == "rotate_128":
            timings["first_rotate_128"] = time.perf_counter_ns() - start
            assert _numpy._NUMBA_ROTATE.nopython_signatures
        if name.startswith("rotate_"):
            np.testing.assert_allclose(
                value, np.tile(scalar.rotate(q, v), (len(value), 1))
            )
        timings[name] = (
            statistics.median(timeit.repeat(fn, number=repeat, repeat=REPETITIONS))
            * 1e9
            / repeat
        )
    return timings


def compare(refs, rounds):
    revisions = [
        subprocess.check_output(
            ["git", "rev-parse", "--verify", ref + "^{commit}"], text=True
        ).strip()
        for ref in refs
    ]
    if revisions[0] == revisions[1]:
        raise ValueError("Choose two distinct revisions")
    runs = {rev: [] for rev in revisions}
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder).resolve()
        for rev in runs:
            dest = root / rev
            dest.mkdir()
            archive = subprocess.check_output(["git", "archive", rev, "src/quatops"])
            subprocess.run(["tar", "-xf", "-"], input=archive, cwd=dest, check=True)
        for i in range(rounds):
            for rev in reversed(revisions) if i % 2 else revisions:
                env = dict(
                    os.environ,
                    PYTHONPATH=str(root / rev / "src"),
                    NUMBA_CACHE_DIR=str(root / rev / str(i)),
                    PYTHONDONTWRITEBYTECODE="1",
                )
                raw = subprocess.check_output(
                    [sys.executable, str(Path(__file__).resolve()), "--worker"],
                    env=env,
                    cwd=root,
                    text=True,
                )
                runs[rev].append(json.loads(raw))
    summary = {}
    for rev, rows in runs.items():
        summary[rev] = {
            key: [fn(row[key] for row in rows) for fn in (min, statistics.median, max)]
            for key in rows[0]
        }
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "numpy": version("numpy"),
        "numba": version("numba"),
        "revisions": revisions,
        "rounds": rounds,
        "repetitions": REPETITIONS,
        "scalar_calls": SCALAR_CALLS,
        "batch_calls": BATCH_CALLS,
        "layout": "Hamilton wxyz float64, trailing components",
        "runs_ns": runs,
        "min_median_max_ns": summary,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--base", default="origin/main")
    parser.add_argument("--candidate", default="HEAD")
    parser.add_argument("--rounds", type=int, default=5)
    args = parser.parse_args()
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    print(
        json.dumps(
            measure()
            if args.worker
            else compare([args.base, args.candidate], args.rounds),
            indent=2,
        )
    )
