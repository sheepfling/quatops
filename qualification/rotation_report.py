"""Regenerate rotational consistency plots and scores without rerunning prediction."""

from argparse import ArgumentParser
from dataclasses import asdict, dataclass
from json import dumps
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from scipy.stats import chi2

from qualification.friendship import Phase
from qualification.rotation_flight import Predictor
from quatops.numpy.hamilton.wxyz import boxminus

__all__ = ["render"]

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
    def measure(cls, error: np.ndarray, covariance: np.ndarray) -> "_Errors":
        # Whiten in the stored SI chart, then display angular errors in degrees.
        white = np.linalg.solve(np.linalg.cholesky(covariance), error[..., None])[
            ..., 0
        ]
        if not np.isfinite(white).all():
            raise ValueError("invalid posterior or truth")
        return cls(
            squared=np.sum(np.rad2deg(error) ** 2, axis=1),
            covariance=covariance * (180 / np.pi) ** 2,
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
    fig.text(0.06, 0.935, title, color=_INK, weight="bold", size=17)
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


def _comparison(scores: dict[str, dict[str, _Scores]], title: str) -> Figure:
    fig = Figure(figsize=(12, 7))
    fig.subplots_adjust(
        left=0.16, right=0.96, bottom=0.12, top=0.78, hspace=0.56, wspace=0.25
    )
    fig.text(0.06, 0.925, title, color=_INK, weight="bold", size=17)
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


def render(directory: Path) -> None:
    """Write one plot per predictor, a PDF and JSON by flight, phase and altitude."""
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
    scores: dict[str, dict[str, _Scores]] = {}
    with PdfPages(directory / "rotation.pdf") as pdf:
        for predictor in Predictor:
            with np.load(directory / f"{predictor}.npz", allow_pickle=False) as data:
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
            fig = _page(
                result,
                title=f"{profile}   /   {predictor}   /   {hz} Hz   /   star gate {threshold / 1000:g} km",
                time=time,
                dt=dt,
                below=below,
            )
            pdf.savefig(fig)
            fig.savefig(directory / f"{predictor}.png", dpi=145)
            fig.clear()
        fig = _comparison(
            scores,
            f"{profile}   /   {hz} Hz   /   {threshold / 1000:g} km star gate   /   seed {seed}",
        )
        pdf.savefig(fig)
        fig.savefig(directory / "comparison.png", dpi=145)
        fig.clear()
    (directory / "scores.json").write_text(
        dumps(
            {
                "seed": seed,
                "profile": profile,
                "hz": hz,
                "schedule": schedule,
                "star_min_altitude_m": threshold,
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


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    render(parser.parse_args().directory)
