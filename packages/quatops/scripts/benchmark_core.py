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
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import TypedDict, Union

REPETITIONS = 5
SCALAR_CALLS = 5000
BATCH_CALLS = 300


class Comparison(TypedDict):
    """Timing samples and summary statistics for both revisions."""

    python: str
    platform: str
    numpy: str
    numba: str
    revisions: list[str]
    rounds: int
    repetitions: int
    scalar_calls: int
    batch_calls: int
    layout: str
    runs_ns: dict[str, list[dict[str, float]]]
    min_median_max_ns: dict[str, dict[str, list[float]]]


def measure() -> dict[str, float]:
    start = time.perf_counter_ns()
    from quatops.python import hamilton as scalar  # noqa: PLC0415 - time cold imports inside the worker

    imported = time.perf_counter_ns()
    from quatops.numpy.hamilton import wxyz as batch  # noqa: PLC0415 - time cold imports inside the worker

    ready = time.perf_counter_ns()
    import numpy as np  # noqa: PLC0415 - time cold imports inside the worker

    from quatops import _numpy  # noqa: PLC0415 - time cold imports inside the worker

    source = Path(os.environ["PYTHONPATH"])
    for module in (scalar, batch):
        if not module.__file__ or not Path(module.__file__).resolve().is_relative_to(source):
            raise RuntimeError("Benchmark imported a different checkout")
    assert "scripts.behavior_contracts" not in sys.modules
    q, v = (1.0, 2.0, 3.0, 4.0), (1.0, 2.0, 3.0)
    timings: dict[str, float] = {"scalar_import": imported - start, "numpy_import": ready - imported}

    @dataclass(frozen=True)
    class Workload:
        operation: Callable[[], Union[tuple[float, ...], np.ndarray]]
        repetitions: int

    calls = {
        "scalar_rotate": Workload(operation=lambda: scalar.rotate(q, v), repetitions=SCALAR_CALLS),
        "scalar_multiply": Workload(operation=lambda: scalar.multiply(q, q), repetitions=SCALAR_CALLS),
    }
    for n in (32, 128, 4096):
        a, b = np.tile(q, (n, 1)), np.tile(v, (n, 1))

        def rotate_batch(a: np.ndarray = a, b: np.ndarray = b) -> np.ndarray:
            return batch.rotate(a, b)

        calls[f"rotate_{n}"] = Workload(operation=rotate_batch, repetitions=BATCH_CALLS)
    for name, workload in calls.items():
        fn, repeat = workload.operation, workload.repetitions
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


def compare(refs: Sequence[str], rounds: int) -> Comparison:
    revisions = [
        subprocess.check_output(
            ["git", "rev-parse", "--verify", ref + "^{commit}"], text=True
        ).strip()
        for ref in refs
    ]
    if revisions[0] == revisions[1]:
        raise ValueError("Choose two distinct revisions")
    repo = subprocess.check_output(
        ["git", "rev-parse", "--show-toplevel"], text=True
    ).strip()
    runs: dict[str, list[dict[str, float]]] = {rev: [] for rev in revisions}
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder).resolve()
        for rev in runs:
            dest = root / rev
            dest.mkdir()
            # Compare pre-monorepo revisions with the current package layout.
            source = "packages/quatops/src/quatops"
            if subprocess.run(
                ["git", "cat-file", "-e", f"{rev}:{source}"], cwd=repo,
                stderr=subprocess.DEVNULL, check=False,
            ).returncode:
                source = "src/quatops"
            archive = subprocess.check_output(
                ["git", "archive", "--prefix=src/quatops/", f"{rev}:{source}"],
                cwd=repo,
            )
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
