"""Run the estimator qualification suite or rebuild its PDF from saved results."""

from argparse import ArgumentParser
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from json import dumps, loads
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.image import imread

from qualification import (
    flight_benchmark,
    flight_faults,
    joint_imm,
    launch_alignment,
    navigation_checks,
)
from qualification.rotation_flight import Predictor
from quatops.numpy.hamilton.wxyz import boxminus

__all__ = ["run"]


@dataclass(frozen=True, slots=True, kw_only=True)
class _Metrics:
    seed: int
    method: str
    angle_deg: float
    position_m: float
    velocity_m_s: float
    attitude_nees: float


def _compare(directory: Path, output: Path, pdf: PdfPages) -> list[_Metrics]:
    with np.load(directory / "sensors.npz", allow_pickle=False) as stream:
        seed = int(stream["seed"])
        profile = str(stream["profile"])
        t = stream["seconds"]
        dt = stream["dt"]
        q = stream["truth_wxyz"]
        pv = stream["truth_pv"]
    with np.load(output / f"{seed}.npz", allow_pickle=False) as run:
        if (
            int(run["seed"]) != seed
            or str(run["profile"]) != profile
            or not np.array_equal(run["seconds"], t)
        ):
            raise ValueError("mismatched joint IMM trace")
        prob = run["probability"]
        if not np.allclose(prob.sum(axis=1), 1, rtol=0, atol=1e-12) or np.any(prob < 0):
            raise ValueError("invalid posterior weights")
        labels = run["names"]
        cov = run["covariance"]
        np.linalg.cholesky(cov)
        corrected = bool(run["correct_gain"])
        posterior = run["attitude_wxyz"]
        translation = run["pv"]
    fig = Figure(figsize=(12, 8), layout="constrained")
    axes = fig.subplots(4, 1, sharex=True)
    axes[0].stackplot(
        t / 60,
        prob.T,
        labels=labels,
        colors=["#e48943", "#078587", "#214268"],
        rasterized=True,
    )
    axes[0].set_ylabel("Mode probability")
    axes[0].legend(ncols=3, loc="upper center", fontsize=9)
    rows = []
    for method, color in (("Joint IMM", "#067d72"), ("Gyro control", "#c55c22")):
        if method == "Gyro control":
            with np.load(directory / "gyro.npz", allow_pickle=False) as control:
                if bool(control["correct_gain"]) != corrected:
                    raise ValueError("different calibration settings")
                posterior = control["attitude_wxyz"]
                translation = control["pv"]
                angle_cov = control["angle_covariance"]
        else:
            angle_cov = cov[:, 6:9, 6:9]
        angle = boxminus(q, posterior, frame="body")
        white = np.linalg.solve(np.linalg.cholesky(angle_cov), angle[..., None])
        diff = translation - pv
        values = np.column_stack(
            [
                np.linalg.norm(x, axis=1)
                for x in (np.rad2deg(angle), diff[:, :3], diff[:, 3:])
            ]
        )
        rms = np.sqrt(np.average(values**2, axis=0, weights=dt))
        rows.append(
            _Metrics(
                seed=seed,
                method=method,
                angle_deg=float(rms[0]),
                position_m=float(rms[1]),
                velocity_m_s=float(rms[2]),
                attitude_nees=float(
                    np.average(np.sum(white**2, axis=(1, 2)), weights=dt)
                ),
            )
        )
        for ax, y, label, value in zip(
            axes[1:],
            values.T,
            ("Angle (°)", "Position (m)", "Velocity (m/s)"),
            rms,
            strict=True,
        ):
            ax.plot(
                t / 60,
                y,
                color=color,
                label=f"{method} RMS {value:.4g}",
                lw=0.65,
                alpha=0.75,
                rasterized=True,
            )
            ax.set_ylabel(label)
    for ax in axes[1:]:
        ax.legend(ncols=2, fontsize=9)
    axes[-1].set_xlabel("Mission time (min)")
    fig.suptitle(
        f"{profile}   /   seed {seed}   /   joint mode probabilities and navigation error"
    )
    pdf.savefig(fig)
    fig.savefig(output / f"joint-{seed}.png", dpi=130)
    return rows


def _fault_page(
    output: Path, seeds: Sequence[int], profile: str, pdf: PdfPages
) -> None:
    sets = [loads((output / f"{s}.json").read_text()) for s in seeds]
    if any(
        data["seed"] != seed or data["profile"] != profile or not data["correct_gain"]
        for data, seed in zip(sets, seeds, strict=True)
    ):
        raise ValueError("mismatched fault results")
    reference = sets[0]["results"]
    for data in sets[1:]:
        for a, b in zip(reference, data["results"], strict=True):
            if any(a[k] != b[k] for k in ("method", "fault", "duration_s")):
                raise ValueError("inconsistent fault schedules")
    fig = Figure(figsize=(12, 8), layout="constrained")
    axes = fig.subplots(2, 2)
    for predictor in Predictor:
        durations = [
            r["duration_s"]
            for r in reference
            if r["fault"] == "gyro" and r["method"] == predictor
        ]
        for col, field in enumerate(("peak_deg", "peak_m")):
            points = np.array(
                [
                    [
                        r[field]
                        for r in data["results"]
                        if r["fault"] == "gyro" and r["method"] == predictor
                    ]
                    for data in sets
                ]
            )
            axes[0, col].plot(
                durations, np.median(points, axis=0), "o-", label=predictor
            )
    for col, ylabel in enumerate(
        ("Peak attitude error (°)", "Peak position error (m)")
    ):
        ax = axes[0, col]
        ax.set(xlabel="Gyro outage (s)", ylabel=ylabel, yscale="log")
        ax.legend(fontsize=8)
    for ax, field, unit in zip(
        axes[1], ("peak_deg", "peak_m"), ("°", "m"), strict=True
    ):
        selection = [r for r in sets[0]["results"] if r["fault"] != "gyro"]
        y = np.arange(len(selection))
        for key, label, color in (
            (field, "Fault", "#b54d1c"),
            ("clean_" + field, "Matched control", "#137873"),
        ):
            values = np.array(
                [
                    [r[key] for r in data["results"] if r["fault"] != "gyro"]
                    for data in sets
                ]
            )
            ax.scatter(np.median(values, axis=0), y, color=color, s=19, label=label)
        ax.set_yticks(
            y, [f"{r['fault']}  {r['duration_s']} s" for r in selection], fontsize=8
        )
        ax.set(xlabel=f"Peak error ({unit})", xscale="log")
        ax.legend(fontsize=8)
    fig.suptitle(
        f"{profile}   /   median of {len(seeds)} seed peaks during each disturbance"
    )
    pdf.savefig(fig)
    fig.savefig(output / "faults.png", dpi=135)


def run(
    directories: Sequence[Path],
    output: Path,
    *,
    trials: int = 32,
    workers: int = 1,
    report_only: bool = False,
) -> None:
    """Run matched calibrated 10 Hz captures, writing per-seed evidence and review plots."""
    if not directories:
        raise ValueError("provide at least one capture")
    seeds: list[int] = []
    for d in directories:
        with (
            np.load(d / "sensors.npz", allow_pickle=False) as stream,
            np.load(d / "gyro.npz", allow_pickle=False) as control,
        ):
            if (
                not bool(control["correct_gain"])
                or int(stream["hz"]) != 10
                or float(stream["star_min_altitude_m"]) != 80000
                or not bool(stream["coupled"])
            ):
                raise ValueError(
                    "expected calibrated coupled 10 Hz captures with an 80 km gate"
                )
            if not seeds:
                profile = str(stream["profile"])
            if str(stream["profile"]) != profile or int(stream["seed"]) in seeds:
                raise ValueError("use one profile and distinct seeds")
            seeds.append(int(stream["seed"]))
    if not report_only:
        flight_benchmark.compare(directories, output)
        navigation_checks.run(directories[0], output)
        launch_alignment.run(
            output, profile=profile, seed=seeds[0], trials=trials, workers=workers
        )
        for directory, seed in zip(directories, seeds, strict=True):
            flight_faults.run(directory, output / f"{seed}.json")
            joint_imm.run(directory, output / f"{seed}.npz")
    if report_only:
        alignment = loads((output / "alignment.json").read_text())
        stability = loads((output / "stability.json").read_text())
        benchmark = loads((output / "benchmark.json").read_text())
        if (
            any(x["profile"] != profile for x in (alignment, stability, benchmark))
            or stability["seed"] != seeds[0]
            or min(r["seed"] for r in alignment["trials"]) != seeds[0]
            or not benchmark["correct_gain"]
            or {r["seed"] for r in benchmark["cases"]} != set(seeds)
        ):
            raise ValueError("saved studies do not match the requested captures")
    metrics = []
    with PdfPages(output / "review.pdf") as pdf:
        for directory in directories:
            metrics.extend(_compare(directory, output, pdf))
        _fault_page(output, seeds, profile, pdf)
        for page in (
            "alignment",
            "observability",
            "acquisition",
            "entry",
            "deployment",
        ):
            fig = Figure(figsize=(12, 8))
            ax = fig.add_axes((0, 0, 1, 1))
            ax.imshow(imread(output / f"{page}.png"))
            ax.axis("off")
            pdf.savefig(fig, dpi=140)
    (output / "joint.json").write_text(
        dumps([asdict(row) for row in metrics], indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directories", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trials", type=int, default=32)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    run(
        args.directories,
        args.output,
        trials=args.trials,
        workers=args.workers,
        report_only=args.report_only,
    )
