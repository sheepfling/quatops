"""Regenerate rotational consistency plots and scores without rerunning prediction."""

from argparse import ArgumentParser
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from json import dumps
from pathlib import Path
from statistics import fmean

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.transforms import Bbox
from scipy.stats import chi2

from qualification.friendship import Phase
from qualification.rotation_flight import Predictor, _scale
from quatops.numpy.hamilton.wxyz import boxminus, from_xyzw, rotate

__all__ = ["append_pages", "check_navigation", "render"]

_INK = "#17354e"
_TEAL = "#007b75"
_AMBER = "#bf481a"


@dataclass(frozen=True, slots=True, kw_only=True)
class _Consistency:
    rms: float
    predicted_rms: float
    mean_covariance: list[list[float]]
    nees: float
    coverage95: float


@dataclass(frozen=True, slots=True, kw_only=True)
class _Scores:
    seconds: float
    attitude_deg: _Consistency
    terminal_error_deg: float
    star_fixes: int
    tracker_nis: float | None
    interval_rate_rms_deg_s: float
    endpoint_rate_deg_s: _Consistency | None
    gyro_nis: float | None


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class _Errors:
    squared: np.ndarray
    covariance: np.ndarray
    nees: np.ndarray

    @classmethod
    def measure(
        cls, error: np.ndarray, covariance: np.ndarray, *, angular: bool = True
    ) -> "_Errors":
        # Whiten in the stored SI chart, then display angular errors in degrees.
        white = np.linalg.solve(np.linalg.cholesky(covariance), error[..., None])[
            ..., 0
        ]
        if not np.isfinite(white).all():
            raise ValueError("invalid posterior or truth")
        scale = 180 / np.pi if angular else 1.0
        return cls(
            squared=np.sum((scale * error) ** 2, axis=1),
            covariance=covariance * scale**2,
            nees=np.sum(white**2, axis=1),
        )

    def score(self, mask: np.ndarray, dt: np.ndarray) -> _Consistency:
        def average(values: np.ndarray) -> float:
            return float(np.average(values[mask], weights=dt[mask]))

        p = np.average(self.covariance[mask], axis=0, weights=dt[mask])
        return _Consistency(
            rms=average(self.squared) ** 0.5,
            predicted_rms=float(np.sqrt(np.trace(p))),
            mean_covariance=p.tolist(),
            nees=average(self.nees),
            coverage95=average(self.nees <= chi2.ppf(0.95, 3)),
        )


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class _Result:
    attitude: _Errors
    interval_squared: np.ndarray
    endpoint: _Errors | None
    tracker: np.ndarray
    gyro: np.ndarray | None

    def score(self, mask: np.ndarray, dt: np.ndarray) -> _Scores:
        stars = self.tracker[mask]
        fixes = int(np.isfinite(stars).sum())
        return _Scores(
            seconds=float(dt[mask].sum()),
            attitude_deg=self.attitude.score(mask, dt),
            terminal_error_deg=float(np.sqrt(self.attitude.squared[mask][-1])),
            star_fixes=fixes,
            tracker_nis=float(np.nanmean(stars)) if fixes else None,
            interval_rate_rms_deg_s=float(
                np.sqrt(np.average(self.interval_squared[mask], weights=dt[mask]))
            ),
            endpoint_rate_deg_s=self.endpoint.score(mask, dt)
            if self.endpoint is not None
            else None,
            gyro_nis=float(self.gyro[mask].mean()) if self.gyro is not None else None,
        )


def _page(
    result: _Result, *, title: str, time: np.ndarray, dt: np.ndarray, below: np.ndarray
) -> Figure:
    fig = Figure(figsize=(12, 9))
    fig.subplots_adjust(
        left=0.09, right=0.965, top=0.84, bottom=0.08, hspace=0.32, wspace=0.23
    )
    fig.text(
        0.06,
        0.935,
        title,
        color=_INK,
        weight="bold",
        size=13 if len(title) > 76 else 16,
    )
    fig.text(
        0.06,
        0.89,
        "60 s bins   •   Teal shows observations and errors. Navy dashes show predicted RMS. Shading marks time below the star gate.",
        color=_INK,
    )
    axes = fig.subplots(4, 2, sharex=True)
    bins = np.maximum(0, np.ceil(time / 60).astype(int) - 1)
    x = np.arange(bins.max() + 1) + 0.5

    def mean(values: np.ndarray, *, event: bool = False) -> np.ndarray:
        weight = np.isfinite(values).astype(float) if event else dt
        sums = np.bincount(bins, weights=np.nan_to_num(values) * weight)
        total = np.bincount(bins, weights=weight)
        return np.divide(sums, total, out=np.full_like(sums, np.nan), where=total > 0)

    edges = np.flatnonzero(np.diff(np.r_[False, below, False].astype(int)))
    boundaries = np.r_[0.0, time] / 60
    for ax in axes.flat:
        for start, end in edges.reshape(-1, 2):
            ax.axvspan(boundaries[start], boundaries[end], color="#e5edf3")
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=0.25)
        ax.set_xlim(0, len(x))
    for j, (errors, nis, unit) in enumerate(
        ((result.attitude, result.tracker, "°"), (result.endpoint, result.gyro, "°/s"))
    ):
        top, consistency, innovation = axes[:3, j]
        top.set_ylabel(("Attitude" if j == 0 else "End rate") + f" RMS ({unit})")
        consistency.set_ylabel(("Attitude" if j == 0 else "End rate") + " NEES")
        innovation.set_ylabel(("Star" if j == 0 else "Gyro") + " NIS")
        if errors is None:
            for ax in axes[:3, j]:
                ax.text(
                    0.5,
                    0.5,
                    "Gyro used as control",
                    ha="center",
                    transform=ax.transAxes,
                    color=_INK,
                )
                ax.set_yticks([])
            continue
        top.plot(x, np.sqrt(mean(errors.squared)), color=_TEAL)
        top.plot(
            x,
            np.sqrt(mean(np.trace(errors.covariance, axis1=1, axis2=2))),
            ls="--",
            color=_INK,
        )
        consistency.plot(x, mean(errors.nees), color=_TEAL)
        assert nis is not None
        innovation.plot(x, mean(nis, event=True), color=_TEAL)
        for ax in (consistency, innovation):
            ax.axhline(3, color=_AMBER, ls="--")
            if ax.get_ylim()[1] > 20:
                ax.set_yscale("symlog", linthresh=4)
        for ax in axes[:3, j]:
            ax.set_ylim(bottom=0)
    axes[3, 0].bar(
        x, np.bincount(bins, weights=np.isfinite(result.tracker)), width=1, color=_TEAL
    )
    axes[3, 0].set_ylabel("Star fixes")
    axes[3, 1].plot(x, np.sqrt(mean(result.interval_squared)), color=_TEAL)
    axes[3, 1].set_ylabel("Mean rate RMS (°/s)")
    for ax in axes[3]:
        ax.set_ylim(bottom=0)
        ax.set_xlabel("Elapsed minutes")
    return fig


def _comparison(scores: dict[Predictor, dict[str, _Scores]], title: str) -> Figure:
    fig = Figure(figsize=(12, 7))
    fig.subplots_adjust(
        left=0.16, right=0.96, bottom=0.12, top=0.78, hspace=0.56, wspace=0.25
    )
    fig.text(
        0.06,
        0.925,
        title,
        color=_INK,
        weight="bold",
        size=13 if len(title) > 76 else 16,
    )
    fig.text(
        0.06,
        0.862,
        "Matched IMU and star measurements   •   Full-flight RMS and consistency   •   Reference mean of 3 in orange",
        color=_INK,
    )
    rows = [entry["flight"] for entry in scores.values()]
    names = list(scores)

    def available(value: float | None) -> float:
        return np.nan if value is None else value

    panels = {
        "Orientation RMS (°)": [r.attitude_deg.rms for r in rows],
        "Interval rate RMS (°/s)": [r.interval_rate_rms_deg_s for r in rows],
        "Orientation NEES": [r.attitude_deg.nees for r in rows],
        "Endpoint rate NEES": [
            r.endpoint_rate_deg_s.nees if r.endpoint_rate_deg_s else np.nan
            for r in rows
        ],
        "Star NIS": [available(r.tracker_nis) for r in rows],
        "Gyro NIS": [available(r.gyro_nis) for r in rows],
    }
    for i, (ax, (label, values)) in enumerate(
        zip(fig.subplots(3, 2).flat, panels.items(), strict=True)
    ):
        ax.set_title(label, loc="left", weight="bold", color=_INK)
        ax.barh(names, values, color=_TEAL, height=0.56)
        ax.invert_yaxis()
        ax.spines[:].set_visible(False)
        ax.tick_params(
            left=False, bottom=False, labelbottom=False, labelleft=i % 2 == 0
        )
        if i >= 2:
            ax.axvline(3, color=_AMBER, ls="--")
        ax.set_xlim(0, ax.get_xlim()[1] * 1.18)
        for j, v in enumerate(values):
            ax.annotate(
                f"{v:.5f}" if np.isfinite(v) else "Unavailable",
                (v if np.isfinite(v) else 0, j),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                color=_INK,
            )
    fig.text(
        0.06,
        0.045,
        "The gyro-driven filter has no endpoint rate state or gyro innovation. Its interval rate is the bias-corrected sensor reading.",
        color=_INK,
    )
    return fig


def check_navigation(directory: Path, navigation: Mapping[str, np.ndarray]) -> None:
    """Require the first rotation replay to match the navigation flight at block endpoints."""
    with np.load(directory / "sensors.npz", allow_pickle=False) as stream:
        for key in ("profile", "seed", "hz", "star_min_altitude_m", "schedule"):
            if stream[key].item() != navigation[key].item():
                raise ValueError(f"rotation replay has a different {key}")
        time = stream["seconds"]
        blocks = navigation["seconds"]
        indices = np.searchsorted(time, blocks)
        if (
            not len(blocks)
            or blocks[-1] != time[-1]
            or not np.array_equal(time[indices], blocks)
        ):
            raise ValueError("rotation replay has different flight times")
        truth = from_xyzw(navigation["attitude_xyzw"])
        if not np.allclose(
            boxminus(stream["truth_wxyz"][indices], truth, frame="body"), 0, atol=1e-9
        ) or not np.array_equal(stream["phase"][indices], navigation["phase"]):
            raise ValueError("rotation replay has different trajectory")


@dataclass(frozen=True, slots=True, kw_only=True)
class _Calibration:
    attitude_rms_deg: float
    attitude_nees: float
    tracker_nis: float | None
    interval_rate_rms_deg_s: float
    endpoint_rms_deg_s: float | None
    predicted_endpoint_rms_deg_s: float | None
    rate_nees: float | None
    rate_coverage95: float | None
    gyro_nis: float | None


def _pool(rows: Sequence[_Scores]) -> _Calibration:
    """Pool identical schedules, giving each independent seed equal weight."""
    rates = [r.endpoint_rate_deg_s for r in rows if r.endpoint_rate_deg_s is not None]
    return _Calibration(
        attitude_rms_deg=fmean(r.attitude_deg.rms**2 for r in rows) ** 0.5,
        attitude_nees=fmean(r.attitude_deg.nees for r in rows),
        tracker_nis=fmean(r.tracker_nis for r in rows if r.tracker_nis is not None)
        if rows[0].star_fixes
        else None,
        interval_rate_rms_deg_s=fmean(r.interval_rate_rms_deg_s**2 for r in rows)
        ** 0.5,
        endpoint_rms_deg_s=fmean(r.rms**2 for r in rates) ** 0.5 if rates else None,
        predicted_endpoint_rms_deg_s=fmean(r.predicted_rms**2 for r in rates) ** 0.5
        if rates
        else None,
        rate_nees=fmean(r.nees for r in rates) if rates else None,
        rate_coverage95=fmean(r.coverage95 for r in rates) if rates else None,
        gyro_nis=fmean(r.gyro_nis for r in rows if r.gyro_nis is not None)
        if rates
        else None,
    )


def _calibration_page(
    pooled: dict[Predictor, dict[str, _Calibration]], profile: str, seeds: list[int]
) -> Figure:
    fig = Figure(figsize=(13, 9))
    fig.text(
        0.05,
        0.93,
        f"Rotational calibration   /   {profile}   /   {len(seeds)} flight{'s' if len(seeds) != 1 else ''}",
        weight="bold",
        size=15,
        color=_INK,
    )
    fig.text(
        0.05,
        0.882,
        "Angular RMS in degrees and rate RMS in degrees per second. Reference means are 3 for NEES and NIS. Coverage uses the 95% rate ellipsoid.",
        color=_INK,
    )
    ax = fig.add_axes((0.045, 0.12, 0.91, 0.72))
    ax.axis("off")
    rows = []

    def display(value: float | None, precision: int = 2) -> str:
        return "—" if value is None else f"{value:.{precision}f}"

    for section in ("flight", *Phase):
        for name, results in pooled.items():
            if section not in results:
                continue
            r = results[section]
            rows.append(
                [
                    section.title() if name == Predictor.GYRO else "",
                    name,
                    display(r.attitude_rms_deg, 3),
                    display(r.attitude_nees),
                    display(r.tracker_nis),
                    display(r.interval_rate_rms_deg_s, 5),
                    display(r.endpoint_rms_deg_s, 5),
                    display(r.predicted_endpoint_rms_deg_s, 5),
                    display(r.rate_nees),
                    display(r.gyro_nis),
                    "—" if r.rate_coverage95 is None else f"{r.rate_coverage95:.1%}",
                ]
            )
    table = ax.table(
        cellText=rows,
        colLabels=[
            "Phase",
            "Predictor",
            "Angle RMS",
            "Angle NEES",
            "Star NIS",
            "Interval RMS",
            "End RMS",
            "Pred. end",
            "Rate NEES",
            "Gyro NIS",
            "Coverage",
        ],
        colWidths=[0.074, 0.158, *([0.085] * 9)],
        cellLoc="center",
        bbox=Bbox.unit(),
    )
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (i, _), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor(
            _INK
            if not i
            else "#def2ed"
            if i <= len(Predictor)
            else "#edf2f6"
            if ((i - 1) // len(Predictor)) % 2
            else "white"
        )
        cell.set_text_props(
            color="white" if not i else _INK,
            weight="bold" if i <= len(Predictor) else "normal",
        )
    fig.text(
        0.05,
        0.065,
        "Equal weight per seed. Each model sees the same sensor stream within a seed. Dashes indicate unavailable estimates or absent observations.",
        color=_INK,
    )
    return fig


def _acquisition(
    runs: dict[int, dict[Predictor, dict[str, _Scores]]], first: float, profile: str
) -> Figure:
    fig = Figure(figsize=(12, 7))
    fig.subplots_adjust(
        left=0.105, right=0.955, top=0.79, bottom=0.18, wspace=0.26, hspace=0.5
    )
    fig.text(
        0.06,
        0.925,
        f"First star fix   /   {profile}   /   {first:.1f} s",
        weight="bold",
        size=14,
        color=_INK,
    )
    fig.text(
        0.06,
        0.86,
        "Paired predictors by IMU seed. Each window covers up to 60 seconds. The dashed line marks the rate NEES reference of 3.",
        color=_INK,
    )
    axes = fig.subplots(2, 2)
    for j, key in enumerate(("before_first_star", "after_first_star")):
        ticks = np.arange(len(runs))
        for i, (predictor, marker) in enumerate(
            zip(Predictor, ("o", "s", "^", "x"), strict=True)
        ):
            position = ticks + 0.13 * (i - 1.5)
            rows = [trial[predictor][key] for trial in runs.values()]
            axes[0, j].plot(
                position,
                [r.attitude_deg.rms for r in rows],
                marker=marker,
                linestyle="none",
                label=predictor.value,
            )
            if predictor != Predictor.GYRO:
                axes[1, j].plot(
                    position,
                    [r.endpoint_rate_deg_s.nees for r in rows if r.endpoint_rate_deg_s],
                    marker=marker,
                    linestyle="none",
                )
        axes[0, j].set_title(["Before first fix", "From first fix"][j], weight="bold")
        axes[1, j].axhline(3, color=_AMBER, ls="--")
        axes[1, j].set_xlabel("IMU seed")
        for ax, label in zip(
            axes[:, j], ("Attitude RMS (°)", "Rate NEES"), strict=True
        ):
            ax.set_ylabel(label)
            ax.set_xticks(ticks, list(map(str, runs)))
            ax.set_xlim(-0.5, len(runs) - 0.5)
            if ax.get_ylim()[1] > 250:
                ax.set_yscale("log")
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(axis="y", alpha=0.25)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="lower center",
        ncols=4,
        frameon=False,
    )
    return fig


@dataclass(frozen=True, slots=True, kw_only=True)
class _NavigationScore:
    position_m: _Consistency
    velocity_m_s: _Consistency
    star_position_correction_rms_m: float | None
    star_velocity_correction_rms_m_s: float | None


def _navigation(
    directory: Path, title: str, save: Callable[[Figure, str], None]
) -> dict[Predictor, _NavigationScore]:
    """Score each predictor and plot the position and velocity response to star fixes."""
    with np.load(directory / "sensors.npz", allow_pickle=False) as stream:
        directory_seed = stream["seed"]
        truth = stream["truth_pv"]
        dt = stream["dt"]
        time = stream["seconds"] / 60
        stars = np.isfinite(stream["star_wxyz"][:, 0])
    fig = Figure(figsize=(12, 9))
    fig.subplots_adjust(
        left=0.095, right=0.96, bottom=0.09, top=0.84, hspace=0.42, wspace=0.27
    )
    fig.text(0.055, 0.935, title, weight="bold", size=16, color=_INK)
    fig.text(
        0.055,
        0.89,
        "Teal shows error norm, navy shows predicted RMS. Orange dots show the position correction from each star fix alone.",
        color=_INK,
    )
    axes = fig.subplots(4, 3, sharex=True)
    scores = {}
    for row, predictor in zip(axes, Predictor, strict=True):
        with np.load(directory / f"{predictor}.npz", allow_pickle=False) as data:
            err = truth - data["pv"]
            cov = data["pv_covariance"]
            delta = data["star_delta_pv"]
        if not np.array_equal(
            np.isfinite(delta), np.broadcast_to(stars[:, None], delta.shape)
        ):
            raise ValueError("inconsistent star corrections")
        values = []
        for ax, sl, label in zip(
            row[:2],
            (slice(0, 3), slice(3, 6)),
            ("Position (m)", "Velocity (m/s)"),
            strict=True,
        ):
            errors = _Errors.measure(err[:, sl], cov[:, sl, sl], angular=False)
            score = errors.score(np.ones(len(time), dtype=bool), dt)
            values.append(score)
            ax.plot(
                time, np.sqrt(errors.squared), color=_TEAL, lw=0.65, rasterized=True
            )
            ax.plot(
                time,
                np.sqrt(np.trace(errors.covariance, axis1=1, axis2=2)),
                color=_INK,
                lw=1,
            )
            ax.set_title(f"{label}  ·  RMS {score.rms:.3g}", fontsize=10)
        row[0].set_ylabel(predictor.value, fontsize=9)
        row[2].scatter(
            time[stars], np.linalg.norm(delta[stars, :3], axis=1), s=2, color=_AMBER
        )
        row[2].set_title("Star correction (m)", fontsize=10)

        def rms(correction: np.ndarray) -> float | None:
            return (
                float(np.sqrt(np.mean(np.sum(correction**2, axis=1))))
                if stars.any()
                else None
            )

        scores[predictor] = _NavigationScore(
            position_m=values[0],
            velocity_m_s=values[1],
            star_position_correction_rms_m=rms(delta[stars, :3]),
            star_velocity_correction_rms_m_s=rms(delta[stars, 3:]),
        )
    for ax in axes.flat:
        ax.grid(alpha=0.18)
    fig.supxlabel("Mission time (min)")
    save(fig, "coupled-" + str(int(directory_seed)))
    return scores


def _coupling(directory: Path, title: str, corrected: bool) -> Figure:
    """Isolate the effect of the starting orientation on a common body reading."""
    with np.load(directory / "sensors.npz", allow_pickle=False) as stream:
        t = stream["seconds"]
        dt = stream["dt"]
        truth = stream["truth_wxyz"]
        force = stream["force"] * _scale(str(stream["profile"]), corrected)[:3]
        star = np.isfinite(stream["star_wxyz"][:, 0])
        phase = stream["phase"]
        velocity = stream["truth_pv"][:, 3:]
    with np.load(directory / "gyro.npz", allow_pickle=False) as run:
        attitude = run["attitude_wxyz"]
        velocity_error = run["pv"][:, 3:] - velocity
        correction = run["star_delta_pv"][:, 3:]
    # Sample k measures force in the axes at k-1. Skip the unrecorded initial attitude.
    effect = rotate(attitude[:-1], force[1:]) - rotate(truth[:-1], force[1:])
    angle = np.rad2deg(np.linalg.norm(boxminus(attitude, truth, frame="body"), axis=1))
    fig = Figure(figsize=(12, 9))
    fig.subplots_adjust(
        top=0.84, bottom=0.09, left=0.105, right=0.96, hspace=0.29, wspace=0.22
    )
    fig.text(0.055, 0.94, title, weight="bold", size=15, color=_INK)
    fig.text(
        0.055,
        0.89,
        "Same IMU force rotated by estimated and true starting attitudes. Bias and gravity are held fixed in the difference.",
        color=_INK,
    )
    axes = fig.subplots(4, 2, sharex="col")
    for col, (event, label) in enumerate(
        ((star, "First star fix"), (phase == Phase.CHUTE, "Canopy deployment"))
    ):
        hits = np.flatnonzero(event)
        if not len(hits):
            axes[0, col].set_title(label + " unavailable")
            continue
        x = t - t[hits[0]]
        mask = np.abs(x) <= 60
        selected = mask[1:]
        axes[0, col].set_title(label)
        axes[0, col].plot(x[mask], angle[mask], color=_TEAL)
        axes[1, col].plot(
            x[1:][selected], np.linalg.norm(effect[selected], axis=1), color=_TEAL
        )
        axes[2, col].plot(
            x[1:][selected],
            np.linalg.norm(effect[selected], axis=1) * dt[1:][selected],
            color=_TEAL,
        )
        axes[3, col].plot(
            x[mask], np.linalg.norm(velocity_error[mask], axis=1), color=_INK
        )
        axes[3, col].scatter(
            x[mask & star],
            np.linalg.norm(correction[mask & star], axis=1),
            s=12,
            color=_AMBER,
        )
        axes[3, col].set_xlabel("Seconds from event")
        for ax in axes[:, col]:
            ax.axvline(0, ls="--", color=_INK, alpha=0.4)
            ax.grid(alpha=0.15)
    for ax, label in zip(
        axes[:, 0],
        (
            "Attitude error (°)",
            "Force effect (m/s²)",
            "One step Δv (m/s)",
            "Velocity (m/s)",
        ),
        strict=True,
    ):
        ax.set_ylabel(label)
    fig.text(
        0.105,
        0.02,
        "Bottom row    /    Navy shows posterior velocity error. Orange dots show velocity changes from star updates alone.",
        color=_INK,
    )
    return fig


def append_pages(
    directories: Sequence[Path], *, pdf: PdfPages, output: Path, formats: Sequence[str]
) -> None:
    """Add the first replay's plots and pooled calibration for matching seeds."""
    directory = directories[0]
    output.mkdir(parents=True, exist_ok=True)

    def save(fig: Figure, name: str) -> None:
        pdf.savefig(fig)
        for fmt in formats:
            fig.savefig(output / f"{name}.{fmt}", dpi=145)
        fig.clear()

    with np.load(directory / "sensors.npz", allow_pickle=False) as stream:
        time = stream["seconds"]
        dt = stream["dt"]
        phase = stream["phase"]
        truth = stream["truth_wxyz"]
        rate = stream["body_rate"]
        stars = np.isfinite(stream["star_wxyz"][:, 0])
        threshold = float(stream["star_min_altitude_m"])
        below = stream["altitude"] < threshold
        profile = str(stream["profile"])
        hz = int(stream["hz"])
        seed = int(stream["seed"])
        schedule = str(stream["schedule"])
        coupled = bool(stream.get("coupled", False))
        kind = "Coupled INS" if coupled else "Rotation only"
        if coupled:
            truth_pv = stream["truth_pv"]
            gps_schedule = np.isfinite(stream["gps"][:, 0])
    with np.load(directory / "gyro.npz", allow_pickle=False) as first_run:
        corrected = bool(first_run.get("correct_gain", False))
    if corrected:
        kind += " (gain corrected)"
    if np.any(stars & below):
        raise ValueError("star tracker below minimum altitude")
    initial = np.vstack(([1.0, 0.0, 0.0, 0.0], truth[:-1]))
    interval = boxminus(truth, initial, frame="body") / dt[:, None]
    masks = {
        "flight": np.ones(len(dt), dtype=bool),
        "below_gate": below,
        "above_gate": ~below,
        **{p.value: phase == p for p in Phase},
    }
    if stars.any():
        first = float(time[stars][0])
        masks["before_first_star"] = (time >= first - 60) & (time < first)
        masks["after_first_star"] = (time >= first) & (time < first + 60)
    runs: dict[int, dict[Predictor, dict[str, _Scores]]] = {}
    navigation: dict[int, dict[Predictor, _NavigationScore]] = {}
    density = None
    for path in directories:
        with np.load(path / "sensors.npz", allow_pickle=False) as other:
            trial_seed = int(other["seed"])
            if trial_seed in runs:
                raise ValueError("rotation ensemble requires distinct seeds")
            if (
                bool(other.get("coupled", False)) != coupled
                or (
                    coupled
                    and (
                        not np.array_equal(other["truth_pv"], truth_pv)
                        or not np.array_equal(
                            np.isfinite(other["gps"][:, 0]), gps_schedule
                        )
                    )
                )
                or str(other["profile"]) != profile
                or int(other["hz"]) != hz
                or str(other["schedule"]) != schedule
                or float(other["star_min_altitude_m"]) != threshold
                or not np.array_equal(other["seconds"], time)
                or not np.array_equal(other["dt"], dt)
                or not np.array_equal(other["phase"], phase)
                or not np.array_equal(other["truth_wxyz"], truth)
                or not np.array_equal(other["body_rate"], rate)
                or not np.array_equal(other["altitude"] < threshold, below)
                or not np.array_equal(np.isfinite(other["star_wxyz"][:, 0]), stars)
            ):
                raise ValueError(
                    "rotation ensemble requires matching flight and sensor settings"
                )
        if coupled:
            navigation[trial_seed] = _navigation(
                path, f"{kind}   /   {profile}   /   seed {trial_seed}", save
            )
        scores: dict[Predictor, dict[str, _Scores]] = {}
        runs[trial_seed] = scores
        for predictor in Predictor:
            with np.load(path / f"{predictor}.npz", allow_pickle=False) as data:
                if bool(data.get("correct_gain", False)) != corrected:
                    raise ValueError(
                        "rotation ensemble requires matching gain correction"
                    )
                current = {
                    "acceleration_density": float(data["acceleration_density"]),
                    "jerk_density": float(data["jerk_density"]),
                }
                if density is not None and current != density:
                    raise ValueError(
                        "rotation ensemble requires matching noise densities"
                    )
                density = current
                latent = predictor != Predictor.GYRO
                result = _Result(
                    attitude=_Errors.measure(
                        boxminus(truth, data["attitude_wxyz"], frame="body"),
                        data["angle_covariance"],
                    ),
                    interval_squared=np.sum(
                        np.rad2deg(interval - data["interval_rate"]) ** 2, axis=1
                    ),
                    endpoint=_Errors.measure(
                        rate - data["rate"], data["rate_covariance"]
                    )
                    if latent
                    else None,
                    tracker=data["star_nis"],
                    gyro=data["gyro_nis"] if latent else None,
                )
            if not np.array_equal(np.isfinite(result.tracker), stars):
                raise ValueError("inconsistent star updates")
            scores[predictor] = {
                name: result.score(mask, dt)
                for name, mask in masks.items()
                if mask.any()
            }
            if trial_seed == seed:
                fig = _page(
                    result,
                    title=f"{kind}   /   {profile}   /   {predictor}   /   {hz} Hz   /   seed {seed}",
                    time=time,
                    dt=dt,
                    below=below,
                )
                save(fig, predictor.value)
    if coupled:
        save(
            _coupling(
                directory,
                f"Gyro coupling   /   {profile}   /   seed {seed}   /   gain correction {'on' if corrected else 'off'}",
                corrected,
            ),
            "coupling",
        )
    scores = runs[seed]
    pooled = {
        k: {
            name: _pool([trial[k][name] for trial in runs.values()])
            for name in scores[k]
        }
        for k in Predictor
    }
    save(
        _comparison(
            scores,
            f"{kind}   /   {profile}   /   {hz} Hz   /   {threshold / 1000:g} km star gate   /   seed {seed}",
        ),
        "comparison",
    )
    save(_calibration_page(pooled, f"{kind} / {profile}", list(runs)), "calibration")
    if "before_first_star" in scores[Predictor.GYRO]:
        save(_acquisition(runs, first, f"{kind} / {profile}"), "first-star")
    (output / "scores.json").write_text(
        dumps(
            {
                "correct_gain": corrected,
                "coupled": coupled,
                "navigation_by_seed": {
                    str(k): {name: asdict(row) for name, row in rows.items()}
                    for k, rows in navigation.items()
                },
                "seed": seed,
                "profile": profile,
                "hz": hz,
                "schedule": schedule,
                "star_min_altitude_m": threshold,
                "seeds": list(runs),
                "first_star_s": first if stars.any() else None,
                "additional_predictors_by_seed": {
                    str(k): {
                        name: {phase: asdict(row) for phase, row in rows.items()}
                        for name, rows in trial.items()
                    }
                    for k, trial in runs.items()
                    if k != seed
                },
                "density": density,
                "calibration": {
                    k: {name: asdict(row) for name, row in group.items()}
                    for k, group in pooled.items()
                },
                "predictors": {
                    k: {name: asdict(row) for name, row in rows.items()}
                    for k, rows in scores.items()
                },
            },
            allow_nan=False,
            indent=2,
        )
        + "\n"
    )


def render(directory: Path, *, additional: Sequence[Path] = ()) -> None:
    """Generate rotational plots, scores and a calibration summary."""
    with PdfPages(directory / "rotation.pdf") as pdf:
        append_pages(
            [directory, *additional], pdf=pdf, output=directory, formats=("png",)
        )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--additional", type=Path, action="append", default=[])
    args = parser.parse_args()
    render(args.directory, additional=args.additional)
