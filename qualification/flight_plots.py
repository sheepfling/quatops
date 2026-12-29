"""Render synthetic Friendship 7 diagnostics from one or more independent replays."""

from argparse import ArgumentParser
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from itertools import accumulate
from json import dumps
from pathlib import Path

import numpy as np
from matplotlib import rc_context
from matplotlib.axes import Axes
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import SymLogNorm
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from matplotlib.transforms import Bbox
from pydantic import TypeAdapter
from scipy.stats import chi2

from qualification import friendship as flight
from qualification import rotation_report
from qualification._flight_dynamics import _wind_ramp
from qualification._flight_geometry import east_at
from qualification.canopy_truth import CanopyProfile
from qualification.friendship_imu import LaunchVehicle
from qualification.navigation_scores import NavigationReport, NavigationScore, evaluate

__all__ = ["render"]

_INK = "#16324b"
_TEAL = "#008578"
_ORANGE = "#ce542f"
_COLORS = [
    "#395670",
    "#5398c1",
    "#d85c33",
    "#13675b",
    "#1da68a",
    "#91c6ae",
    "#704490",
    "#a074b9",
    "#deabd2",
    "#c53872",
]
_GROUPS = [
    "Position · m",
    "Velocity · m/s",
    "Local angle · °",
    "Accel bias · m/s²",
    "Gyro bias · µrad/s",
]
_SCALE = np.repeat([1.0, 1.0, 180 / np.pi, 1.0, 1e6], 3)
_LABELS = [f"{name}{axis}" for name in ("p", "v", "θ", "ba", "bg") for axis in "xyz"]
_CONFIG = (
    "version",
    "profile",
    "hz",
    "orbits",
    "algorithm",
    "square_root",
    "profile_noise",
    "early_entry",
    "schedule",
    "star_min_altitude_m",
    "noise_profile",
    "entry_models",
    "lifting",
    "inflation_s",
    "blind",
    "powered",
    "vehicle",
    "adaptive_intervals",
    "adaptive_canopy",
    "coupled_canopy",
    "canopy_noise",
    "phase_refresh",
    "mode_refresh",
    "canopy_force_floor",
    "canopy_stress",
    "canopy_profile",
)
type _Archive = dict[str, np.ndarray]


def _load(path: Path) -> _Archive:
    with np.load(path, allow_pickle=False) as archive:
        if int(archive["version"]) not in (1, 2, 3, 4):
            raise ValueError("unsupported flight trace version")
        data = dict(archive)
        if int(archive["version"]) == 1:
            data.update(
                entry_models=np.asarray("csac"),
                lifting=np.asarray(False),
                inflation_s=np.asarray(0.0),
                blind=np.asarray(False),
            )
        data.setdefault("adaptive_intervals", np.asarray(False))
        data.setdefault("adaptive_canopy", np.asarray(False))
        data.setdefault("coupled_canopy", np.asarray(False))
        data.setdefault("canopy_noise", np.asarray(flight._AIR_NOISE))
        rates = flight.FlightRates()
        data.setdefault("phase_refresh", np.asarray(rates.phase))
        data.setdefault("mode_refresh", np.asarray(rates.drag))
        data.setdefault("canopy_force_floor", np.asarray(0.0))
        data.setdefault("canopy_stress", np.asarray(flight.CanopyStress.NONE.value))
        data.setdefault("canopy_profile", np.asarray(""))
        data.setdefault("early_entry", np.asarray(False))
        data.setdefault("star_min_altitude_m", np.asarray(0.0))
        data.setdefault("schedule", np.asarray("standard"))
        data.setdefault("noise_profile", np.asarray(""))
        data.setdefault("powered", np.asarray(False))
        data.setdefault("vehicle", np.asarray(""))
        return data


def _separations(hardware: str) -> list[float]:
    vehicle = (
        TypeAdapter(LaunchVehicle).validate_json(hardware)
        if hardware
        else LaunchVehicle()
    )
    return list(accumulate(s.duration for s in vehicle.stages[:-1]))


def _scores(d: _Archive) -> np.ndarray:
    def marginal(k: int) -> np.ndarray:
        error = d["error"][:, k : k + 3]
        covariance = d["covariance"][:, k : k + 3, k : k + 3]
        return np.sum(
            error * np.linalg.solve(covariance, error[..., None])[..., 0], axis=1
        )

    return np.column_stack(
        [
            d["pv_nees"],
            d["attitude_nees"],
            d["joint_nees"],
            (d["pv_white"] ** 2).sum(axis=1),
            (d["star_white"] ** 2).sum(axis=1),
            *(marginal(k) for k in range(0, 15, 3)),
        ]
    )


def _ensemble(d: _Archive, paths: Sequence[Path]) -> np.ndarray:
    seeds = {int(d["seed"])}
    total = _scores(d)
    for path in paths:
        other = _load(path)
        if int(other["seed"]) in seeds:
            raise ValueError("ensemble needs distinct seeds")
        if any(
            not np.array_equal(d[k], other[k])
            for k in (*_CONFIG, "seconds", "phase", "modes")
        ):
            raise ValueError("ensemble needs matching replay settings and epochs")
        seeds.add(int(other["seed"]))
        total += _scores(other)
    return total / len(seeds)


@dataclass
class _Report:
    data: _Archive
    output: Path
    pdf: PdfPages
    formats: Sequence[str]
    number: int = 0

    def colors(self) -> list[str]:
        colors = []
        vector = iter(["#bd5326", "#e08c39", "#f5bf63"])
        base = iter(_COLORS[3:6])
        canopy = iter(_COLORS[6:])
        for name in self.data["modes"]:
            if name == "chute/wind":
                colors.append("#116caa")
            elif name == "chute/oscillating":
                colors.append("#b57307")
            elif name == "chute/inflating":
                colors.append(_COLORS[-1])
            elif name.startswith("entry/cvac/"):
                colors.append(next(vector))
            elif name.startswith("entry/"):
                colors.append(next(base))
            elif name.startswith("chute/"):
                colors.append(next(canopy))
            else:
                colors.append(_COLORS[len(colors)])
        return colors

    def page(self, title: str, note: str, *, trials: int = 1) -> Figure:
        self.number += 1
        fig = Figure(figsize=(13, 8))
        fig.subplots_adjust(
            left=0.087, right=0.962, top=0.815, bottom=0.098, wspace=0.27, hspace=0.51
        )
        fig.text(
            0.045,
            0.947,
            "SYNTHETIC 6-DOF   •   NAVIGATION IMM"
            if self.data["powered"]
            else "FRIENDSHIP 7     /     SYNTHETIC FLIGHT     •     NAVIGATION IMM",
            fontsize=10,
            color=_TEAL,
            weight="bold",
        )
        d = self.data
        tuning = "profile" if d["profile_noise"] else "fixed"
        eligibility = "sensor gates" if d["blind"] else "scheduled"
        if d["noise_profile"]:
            tuning = str(d["noise_profile"])
        if d["early_entry"]:
            eligibility = "early"
        if d["schedule"] != "standard":
            eligibility += f" / {d['schedule']}"
        truth = "lift" if d["lifting"] else "drag"
        if d["canopy_stress"] != flight.CanopyStress.NONE:
            truth += f" / {d['canopy_stress']}"
        history = f"seed {d['seed']}" if trials == 1 else f"{trials} seeds"
        method = str(d["algorithm"]).upper() + (" · root" if d["square_root"] else "")
        fig.text(
            0.96,
            0.947,
            f"{d['profile']}    /    {d['hz']} Hz    /    {method}  /  {tuning}  /  {truth}  /  {eligibility}  /  {history}      •      {self.number:02}",
            ha="right",
            fontsize=10,
        )
        fig.text(0.045, 0.892, title, fontsize=24, weight="bold")
        fig.text(0.046, 0.855, note, fontsize=11, color="#496578")
        return fig

    def save(self, fig: Figure, name: str) -> None:
        self.pdf.savefig(fig, dpi=145)
        for fmt in self.formats:
            fig.savefig(self.output / f"{name}.{fmt}", dpi=145)
        fig.clear()

    def timeline(self, ax: Axes, label: str, *, bottom: bool = True) -> None:
        time = self.data["seconds"] / 60
        phases = self.data["phase"]
        for i in np.flatnonzero(phases[:-1] != phases[1:]):
            ax.axvline(time[i], lw=0.85, ls="--", color="#7a91a2")
        ax.set_xlim(0, time[-1])
        ax.set_ylabel(label)
        ax.grid(axis="y", color="#dae4ea", lw=0.65)
        ax.set_axisbelow(True)
        if bottom:
            ax.set_xlabel("Elapsed minutes")
        else:
            ax.tick_params(labelbottom=False)

    def overview(self) -> None:
        d = self.data
        t = d["seconds"] / 60
        fig = self.page(
            "Navigation error through splashdown",
            "Vector magnitudes at block endpoints. Dashed lines mark phase boundaries. Acceleration compares interval means.",
        )
        axes = fig.subplots(5, 1)
        fig.subplots_adjust(hspace=0.18)
        for i, (ax, label, v) in enumerate(
            zip(
                axes,
                ["Position  m", "Velocity  m/s", "Attitude  °", "Accel.  m/s²"],
                [
                    d["error"][:, :3],
                    d["error"][:, 3:6],
                    np.rad2deg(d["error"][:, 6:9]),
                    d["imu_acceleration"] - d["acceleration"],
                ],
            )
        ):
            y = np.linalg.norm(v, axis=1)
            ax.plot(t, y, color=_TEAL if i % 2 else _INK, lw=0.85)
            ax.set_ylim(0, None)
            self.timeline(ax, label, bottom=False)
        groups = list(flight.Phase)
        probs = [
            d["posterior"][:, np.char.startswith(d["modes"], phase.value)].sum(axis=1)
            for phase in groups
        ]
        axes[-1].stackplot(
            t,
            *probs,
            colors=[_COLORS[i] for i in [0, 1, 2, 3, 6]],
            labels=[p.value.title() for p in groups],
            step="post",
        )
        axes[-1].set_ylim(0, 1)
        self.timeline(axes[-1], "Phase mass")
        axes[-1].legend(ncols=5, loc="upper center", bbox_to_anchor=(0.5, -0.54))
        fig.subplots_adjust(bottom=0.145)
        self.save(fig, "overview")

    def trajectory(self) -> None:
        d = self.data
        t = d["seconds"] / 60
        xyz = d["position"] / 1000
        fig = self.page(
            "Orbit and return",
            "Inertial coordinates in km. Ground track assumes a spherical Earth with zero initial meridian offset.",
        )
        orbit = fig.add_subplot(121, projection="3d")
        orbit.plot(*xyz.T, color=_TEAL)
        orbit.scatter(*xyz[[0, -1]].T, c=[_INK, _ORANGE], s=38)
        if d["powered"]:
            orbit.set_box_aspect(np.ptp(xyz, axis=0))
        orbit.set(
            xlabel="X",
            ylabel="Y",
            zlabel="Z",
            title="Inertial flight path"
            if d["powered"]
            else "Trajectory   /   vertical scale exaggerated",
        )
        alt = fig.add_subplot(222)
        alt.plot(t, np.linalg.norm(xyz, axis=1) - flight._R / 1000, color=_TEAL)
        self.timeline(alt, "Altitude · km")
        track = fig.add_subplot(224)
        lon = (
            np.rad2deg(np.arctan2(xyz[:, 1], xyz[:, 0]) - flight._SPIN * d["seconds"])
            + 180
        ) % 360 - 180
        lat = np.rad2deg(np.arctan2(xyz[:, 2], np.hypot(xyz[:, 0], xyz[:, 1])))
        track.scatter(lon, lat, c=t, cmap="viridis", s=3, rasterized=True)
        track.set(
            xlabel="Longitude · °",
            ylabel="Latitude · °",
            title="Ground track   /   purple to yellow in time order",
        )
        self.save(fig, "trajectory")

    def powered(self) -> None:
        d = self.data
        if not d["powered"]:
            return
        fig = self.page(
            "Powered ascent and body motion",
            "Truth at navigation block endpoints. Body rates are resolved in spacecraft axes. Dashed lines separate stages or flight phases.",
        )
        axes = fig.subplots(3, 2)
        launch = d["phase"] == "ascent"
        seconds = d["seconds"][launch]
        speed = np.linalg.norm(d["velocity"][launch], axis=1)
        altitude = np.linalg.norm(d["position"][launch], axis=1) - flight._R
        omega = np.rad2deg(d["body_rate"])
        separations = _separations(str(d["vehicle"]))
        for i, (label, y) in enumerate(
            [
                ("Altitude · km", altitude / 1000),
                ("Speed · km/s", speed / 1000),
                ("Angular speed · °/s", np.linalg.norm(omega[launch], axis=1)),
            ]
        ):
            ax = axes[i, 0]
            ax.plot(seconds, y, color=_TEAL)
            for event in separations:
                ax.axvline(event, ls="--", color=_INK, lw=0.9)
            ax.set_ylabel(label)
            ax.grid(axis="y", alpha=0.25)
            ax.set_xlim(0, seconds[-1])
            other = axes[i, 1]
            other.plot(d["seconds"] / 60, omega[:, i], color=_INK, lw=0.9)
            self.timeline(other, "XYZ"[i] + " rate · °/s", bottom=i == 2)
        axes[0, 0].set_title("Launch to cutoff")
        axes[0, 1].set_title("Angular velocity through splashdown")
        axes[2, 0].set_xlabel("Seconds from launch")
        self.save(fig, "powered")

    def reconstruction(self) -> None:
        d = self.data
        t = d["seconds"] / 60
        fig = self.page(
            "Translation in inertial axes",
            "Truth in navy, navigation estimate in orange dashes. Acceleration also shows the prior model in teal. Curves overlap at flight scale.",
        )
        axes = fig.subplots(3, 3)
        for i, key in enumerate(["position", "velocity", "acceleration"]):
            actual = d[key]
            estimate = (
                actual - d["error"][:, 3 * i : 3 * i + 3]
                if i < 2
                else d["imu_acceleration"]
            )
            for j, ax in enumerate(axes[i]):
                ax.plot(t, actual[:, j], color=_INK, lw=2)
                if i == 2:
                    ax.plot(t, d["model_acceleration"][:, j], color=_TEAL, lw=0.8)
                ax.plot(t, estimate[:, j], color=_ORANGE, ls="--", lw=1)
                self.timeline(
                    ax,
                    ["Position · m", "Velocity · m/s", "Accel. · m/s²"][i]
                    if j == 0
                    else "",
                    bottom=i == 2,
                )
                if i == 0:
                    ax.set_title("XYZ"[j])
        self.save(fig, "translation")
        fig = self.page(
            "Acceleration reconstruction error",
            "Truth minus IMU reconstruction (navy) and truth minus the predicted change in velocity per second (teal).",
        )
        for i, row in enumerate(fig.subplots(2, 3)):
            for j, ax in enumerate(row):
                diff = (
                    d["acceleration"] - d[["imu_acceleration", "model_acceleration"][i]]
                )
                ax.plot(t, diff[:, j], color=[_INK, _TEAL][i], lw=0.75)
                ax.set_title(["IMU", "Prediction"][i] + "   /   " + "XYZ"[j])
                self.timeline(ax, "m/s²", bottom=i == 1)
        self.save(fig, "acceleration")

    def rotation_summary(self, report: NavigationReport) -> None:
        d = self.data
        threshold = float(d["star_min_altitude_m"]) / 1000
        fig = self.page(
            "Joint navigation IMM   /   attitude and gyro control",
            f"Star fixes require altitude ≥ {threshold:g} km. Interval rates use the rotation over each navigation block. NEES and NIS reference mean is 3.",
        )
        ax = fig.add_axes((0.09, 0.56, 0.86, 0.24))
        time = d["seconds"] / 60
        altitude = (np.linalg.norm(d["position"], axis=1) - flight._R) / 1000
        stars = np.isfinite(d["star_white"][:, 0])
        ax.plot(time, altitude, color=_INK, label="Altitude")
        ax.axhline(threshold, color=_ORANGE, ls="--", label="Star gate")
        ax.scatter(
            time[stars],
            altitude[stars],
            s=3,
            color=_TEAL,
            label="Tracker fixes",
            zorder=4,
        )
        self.timeline(ax, "Altitude (km)")
        ax.legend(ncols=3, loc="lower center")
        rows = [
            ("Flight", report.flight),
            *((phase.value.title(), score) for phase, score in report.phases.items()),
        ]
        self.rotation_table(fig, rows, bottom=0.17, height=0.29)
        fig.text(
            0.046,
            0.10,
            "Predicted RMS uses the trace of the mean local angle covariance. Star NIS averages available fixes only.",
            color=_INK,
        )
        fig.text(
            0.046,
            0.065,
            "This filter uses gyro control. Endpoint rate covariance, rate NEES and gyro NIS apply only to latent-rate predictors.",
            color=_INK,
        )
        self.save(fig, "navigation-rotation")

    def rotation_ensemble(self, reports: dict[int, NavigationReport]) -> None:
        fig = self.page(
            "Joint navigation IMM   /   first star fix",
            "Each window covers up to 60 s before or from the first tracker update. Rates use navigation block intervals.",
            trials=len(reports),
        )
        rows = []
        for seed, report in reports.items():
            rows.append((str(seed), report.flight))
            if report.before_first_star is not None:
                rows.append(("Before", report.before_first_star))
            if report.after_first_star is not None:
                rows.append(("From fix", report.after_first_star))
        self.rotation_table(fig, rows, bottom=0.14, height=0.65)
        fig.text(
            0.046,
            0.072,
            "Seed rows cover the whole flight. The joint filter also uses position, velocity and specific force during tracker outages.",
            color=_INK,
        )
        self.save(fig, f"navigation-seeds-{next(iter(reports))}")

    @staticmethod
    def rotation_table(
        fig: Figure,
        rows: Sequence[tuple[str, NavigationScore]],
        *,
        bottom: float,
        height: float,
    ) -> None:
        table_axis = fig.add_axes((0.045, bottom, 0.91, height))
        table_axis.axis("off")
        values = []
        for label, row in rows:
            values.append(
                [
                    label,
                    f"{row.attitude_deg:.4f}",
                    f"{row.predicted_attitude_rms_deg:.4f}",
                    f"{row.attitude_coverage95:.1%}",
                    f"{row.attitude_nees:.2f}",
                    str(row.stars),
                    f"{row.star_nis:.2f}" if row.star_nis is not None else "—",
                    f"{row.interval_rate_rms_deg_s:.5f}"
                    if row.interval_rate_rms_deg_s is not None
                    else "—",
                ]
            )
        table = table_axis.table(
            cellText=values,
            colLabels=[
                "Segment",
                "RMS (°)",
                "Predicted (°)",
                "95% coverage",
                "Angle NEES",
                "Star fixes",
                "Star NIS",
                "Rate RMS (°/s)",
            ],
            cellLoc="center",
            bbox=Bbox.unit(),
        )
        table.auto_set_font_size(False)
        table.set_fontsize(10)
        for (i, _), cell in table.get_celld().items():
            cell.set_edgecolor("white")
            cell.set_facecolor(
                _INK
                if not i
                else "#e4f1f0"
                if rows[i - 1][0].isdigit() or i == 1
                else "#eef3f6"
                if i % 2 == 0
                else "white"
            )
            cell.set_text_props(
                color="white" if not i else _INK, weight="bold" if i <= 1 else "normal"
            )

    def integration(self) -> None:
        d = self.data
        if "integration_variance" not in d or not d["profile_noise"]:
            return
        fig = self.page(
            "IMU integration by navigation block",
            "Bias-corrected increments in starting axes. Right panels show process uncertainty accumulated within each block before aiding.",
        )
        axes = fig.subplots(3, 2)
        t = d["seconds"] / 60
        angle = 2 * np.arctan2(
            np.linalg.norm(d["delta_rotation_wxyz"][:, 1:], axis=1),
            np.abs(d["delta_rotation_wxyz"][:, 0]),
        )
        for i, values in enumerate(
            [
                np.linalg.norm(d["delta_position"], axis=1),
                np.linalg.norm(d["delta_velocity"], axis=1),
                angle,
            ]
        ):
            unit = ["m", "m/s", "rad"][i]
            left, right = axes[i]
            left.plot(t, values, color=_INK, lw=0.8)
            left.set_title(
                [
                    "Specific force displacement",
                    "Specific force velocity increment",
                    "Rotation magnitude",
                ][i]
            )
            sigma = np.sqrt(d["integration_variance"][:, 3 * i : 3 * i + 3].sum(axis=1))
            right.plot(t, sigma, color=_TEAL, lw=0.8)
            right.set_title("Root sum of axis variances")
            for ax in (left, right):
                self.timeline(ax, unit, bottom=i == 2)
        self.save(fig, "integration")

    def errors(self) -> None:
        d = self.data
        t = d["seconds"] / 60
        sigma = np.sqrt(d["covariance"].diagonal(axis1=1, axis2=2)) * _SCALE
        err = d["error"] * _SCALE
        for start, end, key in [(0, 3, "errors"), (3, 5, "bias-errors")]:
            fig = self.page(
                ["Navigation errors", "IMU bias errors"][int(start > 0)]
                + " and posterior uncertainty",
                "Truth minus estimate in navy. Shading spans ±3σ of each marginal. Angles use local body axes.",
            )
            for i, row in enumerate(fig.subplots(end - start, 3), start=start):
                for j, ax in enumerate(row):
                    k = i * 3 + j
                    bound = 3 * sigma[:, k]
                    ax.fill_between(t, -bound, bound, color="#c5e8e3")
                    ax.plot(t, err[:, k], color=_INK, lw=0.65)
                    self.timeline(ax, _GROUPS[i] if j == 0 else "", bottom=i == end - 1)
                    if i == start:
                        ax.set_title("XYZ"[j])
            self.save(fig, key)
        fig = self.page(
            "IMU bias reconstruction",
            "Simulated additive bias in navy and posterior estimate in orange. Gyroscope values are in microradians per second.",
        )
        for i, row in enumerate(fig.subplots(2, 3)):
            for j, ax in enumerate(row):
                k = i * 3 + j
                truth = d["bias"][:, k] * _SCALE[9 + k]
                ax.plot(t, truth, color=_INK, lw=0.7)
                ax.plot(t, truth - err[:, 9 + k], color=_ORANGE, lw=0.8)
                self.timeline(ax, _GROUPS[3 + i] if j == 0 else "", bottom=i == 1)
                if i == 0:
                    ax.set_title("XYZ"[j])
        self.save(fig, "biases")

    def modes(self) -> None:
        d = self.data
        time = d["seconds"]
        names = d["modes"]
        colors = self.colors()
        display = [
            name.replace("entry/", "CSAC/")
            if name.startswith("entry/") and "cvac" not in name
            else name.replace("entry/cvac/", "CVAC/")
            for name in names
        ]
        phase = d["phase"]

        def start(label: str) -> float:
            return float(time[np.flatnonzero(phase == label)[0] - 1])

        ignition = start("retro")
        deployment = start("chute")
        fig = self.page(
            "How the IMM redistributes probability",
            "Top row after prediction. Bottom row after all observations. Event times use the last block before a phase change.",
        )
        axes = fig.subplots(2, 3)
        fig.subplots_adjust(bottom=0.205)
        for j, (title, epoch, lower, upper) in enumerate(
            [
                ("Retrofire and cutoff", ignition, -10.0, 55.0),
                ("Entry", start("entry"), 0.0, deployment - start("entry")),
                ("Canopy deployment", deployment, -25.0, 25.0),
            ]
        ):
            for i, key in enumerate(["prior", "posterior"]):
                ax = axes[i, j]
                ax.stackplot(time - epoch, *d[key].T, step="post", colors=colors)
                ax.set(xlim=(lower, upper), ylim=(0, 1))
                ax.axvline(0, color=_INK, ls="--")
                if j == 0:
                    ax.axvline(start("entry") - epoch, color=_INK, ls="--")
                    ax.set_ylabel(key.title() + " probability")
                if i == 0:
                    ax.set_title(title)
                else:
                    ax.set_xlabel("Relative seconds")
        fig.legend(
            handles=[
                Patch(color=c, label=n) for c, n in zip(colors, display, strict=True)
            ],
            ncols=6,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.025),
        )
        self.save(fig, "switching")
        fig = self.page(
            "Reconstruction at regime changes",
            "Errors are vector magnitudes. The teal curve uses the model prior and the orange curve uses the IMU. Dashed lines mark the last block before each change.",
        )
        axes = fig.subplots(3, 3)
        fig.subplots_adjust(hspace=0.28, wspace=0.23)
        for j, (title, origin, width) in enumerate(
            [
                ("Retrofire", ignition, 6),
                ("Cutoff", start("entry"), 6),
                ("Canopy deployment", deployment, 4),
            ]
        ):
            mask = np.abs(time - origin) <= width
            x = time[mask] - origin
            for i, ax in enumerate(axes[:, j]):
                if i == 0:
                    ax.set_title(title)
                if i < 2:
                    e = d["error"][mask, 3 * i : 3 * i + 3]
                    ax.plot(x, np.linalg.norm(e, axis=1), ".-", color=_INK)
                    ax.set_ylim(0, None)
                    ax.tick_params(labelbottom=False)
                else:
                    for key, color in [
                        ("model_acceleration", _TEAL),
                        ("imu_acceleration", _ORANGE),
                    ]:
                        a = d[key][mask] - d["acceleration"][mask]
                        ax.semilogy(x, np.linalg.norm(a, axis=1), ".-", color=color)
                    ax.set_xlabel("Relative seconds")
                if j == 0:
                    ax.set_ylabel(
                        ["Position · m", "Velocity · m/s", "Accel. · m/s²"][i]
                    )
                ax.axvline(0, ls="--", color="#8395a3")
                ax.grid(axis="y", alpha=0.25)
        self.save(fig, "transients")
        fig = self.page(
            "Individual model evidence",
            "Each row is a hypothesis. Force evidence is absent during ascent. White indicates no observation or an inactive hypothesis.",
        )
        for i, (ax, key, title) in enumerate(
            zip(
                fig.subplots(4, 1),
                ["prior", "posterior", "force_log_likelihood", "force_nis"],
                [
                    "Predicted probability",
                    "Posterior probability",
                    "Force log likelihood · symmetric log scale",
                    "Force NIS · log₁₀(1 + NIS)",
                ],
                strict=True,
            )
        ):
            z = d[key]
            if i == 3:
                z = np.log10(1 + z)
            mesh = ax.pcolormesh(
                time / 60,
                np.arange(len(names)),
                z.T,
                cmap="RdBu" if i == 2 else "viridis",
                rasterized=True,
                norm=SymLogNorm(linthresh=1) if i == 2 else None,
                shading="nearest",
            )
            ax.set_yticks(np.arange(len(names)), display, fontsize=6)
            ax.set_title(title, fontsize=10, loc="left")
            ax.invert_yaxis()
            bar = fig.colorbar(mesh, ax=ax, pad=0.018, aspect=12)
            if i == 2:
                bar.set_ticks([-1e6, -1e3, -1, 0, 10])
            bar.ax.tick_params(labelsize=8)
            if i == 3:
                ax.set_xlabel("Elapsed minutes")
        fig.subplots_adjust(left=0.14, right=0.99, hspace=0.62)
        self.save(fig, "evidence")

    def parameters(self) -> None:
        d = self.data
        fig = self.page(
            "Estimated motion parameters",
            "Each curve is conditional on its model being active. Shading spans ±3σ. Compare with posterior weights before interpreting weak hypotheses.",
        )
        colors = self.colors()
        axes = fig.subplots(2, 3).flat
        for ax, (prefix, k, label) in zip(
            axes,
            [
                ("retro", 1, "Thrust X · N"),
                ("retro", 2, "Thrust Y · N"),
                ("retro", 3, "Thrust Z · N"),
                ("retro", 4, "Mass · kg"),
                ("entry", 0, "Entry drag"),
                ("chute", 0, "Canopy drag"),
            ],
            strict=True,
        ):
            for j, name in enumerate(d["modes"]):
                if not name.startswith(prefix):
                    continue
                t = d["seconds"]
                if k == 0 and "cvac" in name:
                    if d["entry_models"] != "cvac":
                        continue
                    y = -d["parameters"][:, j, 5]
                    b = 3 * d["parameter_std"][:, j, 5]
                else:
                    y = d["parameters"][:, j, k]
                    b = 3 * d["parameter_std"][:, j, k]
                ax.plot(t, y, color=colors[j], label=name.split("/")[-1])
                ax.fill_between(t, y - b, y + b, color=colors[j], alpha=0.16)
            ax.set(title=label, xlabel="Elapsed seconds")
            ax.ticklabel_format(useOffset=False)
            ax.grid(axis="y", alpha=0.2)
            if k == 0:
                ax.legend(fontsize=8, ncols=3)
        self.save(fig, "parameters")

    def deployment(self) -> None:
        d = self.data
        opening = d["modes"] == "chute/inflating"
        if not opening.any():
            return
        fig = self.page(
            "Canopy opening and handoff",
            "Time zero is the first block ending under canopy. Drag estimates are conditional on the opening mode while its probability exceeds 1%.",
        )
        time = d["seconds"]
        t = time - time[np.flatnonzero(d["phase"] == "chute")[0]]
        window = (-2 <= t) & (t <= max(12, float(d["inflation_s"]) + 5))
        t = t[window]
        canopy = np.char.startswith(d["modes"], "chute/")
        mass = d["posterior"][window][:, opening].ravel()
        steady = d["posterior"][window][:, canopy & ~opening].sum(axis=1)
        probability, drag, acceleration, velocity = fig.subplots(2, 2).flat
        probability.stackplot(
            t,
            1 - mass - steady,
            mass,
            steady,
            labels=["Entry", "Opening", "Deployed canopy"],
            colors=[_TEAL, _COLORS[-1], _COLORS[6]],
            step="post",
        )
        probability.set(title="Posterior probability", ylim=(0, 1))
        probability.legend(ncols=3, loc="upper center", bbox_to_anchor=(0.5, -0.12))
        estimate = np.where(
            mass > 0.01, d["parameters"][window][:, opening, 0].ravel(), np.nan
        )
        band = 3 * d["parameter_std"][window][:, opening, 0].ravel()
        drag.fill_between(
            t, estimate - band, estimate + band, color=_COLORS[-1], alpha=0.2
        )
        drag.plot(t, estimate, color=_COLORS[-1], marker=".", label="Estimate ±3σ")
        drag.axhline(
            flight.CANOPY_DRAG, color=_INK, ls="--", label="Fully open nominal"
        )
        drag.set_title("Effective drag · m²/kg")
        drag.legend(loc="lower right")
        for key, label, color in [
            ("acceleration", "Truth", _INK),
            ("model_acceleration", "IMM prior", _ORANGE),
            ("imu_acceleration", "IMU", _TEAL),
        ]:
            acceleration.plot(
                t, np.linalg.norm(d[key][window], axis=1), label=label, color=color
            )
        acceleration.set(
            title="Mean net acceleration magnitude · m/s²", xlabel="Relative seconds"
        )
        acceleration.legend()
        velocity.plot(
            t, np.linalg.norm(d["error"][window, 3:6], axis=1), color=_INK, marker="."
        )
        velocity.set(title="Velocity error magnitude · m/s", xlabel="Relative seconds")
        for ax in fig.axes:
            ax.set_xlim(t[0], t[-1])
            ax.grid(axis="y", alpha=0.2)
        for ax in (acceleration, velocity):
            ax.set_ylim(bottom=0)
        self.save(fig, "deployment")

    def canopy_models(self) -> None:
        d = self.data
        if "chute/wind" not in d["modes"]:
            return
        rows = d["phase"] == "chute"
        t = d["seconds"][rows]
        t = t - t[0]
        colors = self.colors()
        fig = self.page(
            "Which canopy dynamics explain the data?",
            "Posterior mass includes all modes. Parameter estimates are conditional on each mode and shown above 1% probability.",
        )
        mass, wind_e, wind_n, swing = fig.subplots(4, 1, sharex=True)
        fig.subplots_adjust(hspace=0.18)
        names = list(d["parameter_names"])
        for j, name in enumerate(d["modes"]):
            if not name.startswith("chute/"):
                continue
            label = name.split("/")[-1]
            weight = d["posterior"][rows, j]
            mass.step(t, weight, where="post", label=label, color=colors[j])
            if label not in ("wind", "oscillating"):
                continue

            series = d["parameters"][rows, j]
            series[weight <= 0.01] = np.nan
            wind_e.plot(t, series[:, names.index("wind_e")], color=colors[j])
            wind_n.plot(t, series[:, names.index("wind_n")], color=colors[j])
            if label == "oscillating":
                swing.plot(
                    t, series[:, names.index("accel_e")], color=_TEAL, label="East"
                )
                swing.plot(
                    t, series[:, names.index("accel_n")], color=_ORANGE, label="North"
                )
        if d["canopy_profile"] and d["canopy_stress"] in (
            flight.CanopyStress.WIND,
            flight.CanopyStress.COMBINED,
        ):
            profile = CanopyProfile.from_json(str(d["canopy_profile"]))
            age = d["seconds"][rows] - d["seconds"][np.flatnonzero(rows)[0] - 1]
            vectors = [profile.wind(float(x)) for x in age]
            ramp = np.array([_wind_ramp(float(x)) for x in age])
            wind_e.plot(
                t,
                ramp * [v.east for v in vectors],
                color=_INK,
                ls="--",
                label="Simulated wind",
            )
            wind_n.plot(t, ramp * [v.north for v in vectors], color=_INK, ls="--")
            wind_e.legend(loc="upper right")
        if d["coupled_canopy"] and "swing_support_s" in d:
            mass.fill_between(
                t,
                0,
                1,
                where=d["swing_support_s"][rows] > 0,
                step="post",
                color=_TEAL,
                alpha=0.12,
                label="IMU swing cue",
            )
        mass.legend(ncols=5, loc="center right")
        mass.set_ylim(-0.03, 1.03)
        swing.legend(ncols=2, loc="upper right")
        swing.set_xlabel("Seconds from first canopy endpoint")
        for ax, label in zip(
            fig.axes,
            [
                "Probability",
                "East wind · m/s",
                "North wind · m/s",
                "Swing state · m/s²",
            ],
            strict=True,
        ):
            ax.set_ylabel(label)
            ax.set_xlim(t[0], t[-1])
            ax.grid(axis="y", alpha=0.2)
        self.save(fig, "canopy-models")

    def canopy_motion(self) -> None:
        d = self.data
        if d["canopy_stress"] == flight.CanopyStress.NONE:
            return
        rows = d["phase"] == "chute"
        t = d["seconds"][rows]
        t = t - t[0]
        p = d["position"][rows]
        up = p / np.linalg.norm(p, axis=1, keepdims=True)
        east = np.array([east_at(axis) for axis in up])
        north = np.cross(up, east)
        velocity = d["velocity"][rows] - np.cross([0.0, 0.0, flight._SPIN], p)
        error = d["error"][rows]
        fig = self.page(
            "Canopy drift and attitude",
            "Horizontal velocities use the rotating Earth at the true position. Time starts at the first canopy endpoint. Body rates are simulated truth.",
        )
        axes = fig.subplots(2, 2, sharex=True)
        for ax, axis, label in zip(
            axes[0], [east, north], ["East", "North"], strict=True
        ):
            truth = np.sum(velocity * axis, axis=1)
            estimate = truth - np.sum(error[:, 3:6] * axis, axis=1)
            ax.plot(t, truth, color=_INK, label="Truth")
            ax.plot(t, estimate, color=_ORANGE, ls="--", label="IMM")
            ax.set_title(f"{label} velocity · m/s")
            ax.legend(ncols=2)
        rates, angle = axes[1]
        rates.plot(
            t, np.rad2deg(np.linalg.norm(d["body_rate"][rows], axis=1)), color=_TEAL
        )
        rates.set_title("Body rate magnitude · °/s")
        angle.plot(t, np.rad2deg(np.linalg.norm(error[:, 6:9], axis=1)), color=_ORANGE)
        angle.set_title("Attitude error · °")
        for ax in axes[1]:
            ax.set(xlabel="Seconds under canopy", ylim=(0, None))
        for ax in fig.axes:
            ax.set_xlim(t[0], t[-1])
            ax.grid(axis="y", alpha=0.2)
        self.save(fig, "canopy-motion")

    def canopy_consistency(self) -> None:
        d = self.data
        if not d["adaptive_intervals"]:
            return
        canopy = d["phase"] == "chute"
        dt = np.diff(d["seconds"], prepend=0.0)[canopy]
        t = d["seconds"][canopy]
        t = t - t[0]
        nees = d["pv_nees"][canopy]
        nis = np.sum(d["pv_white"][canopy] ** 2, axis=1)
        fig = self.page(
            "Adaptive intervals and canopy consistency",
            f"Steady canopy Q density {float(d['canopy_noise']):g} m²/s³. Time-weighted PV NEES {np.average(nees, weights=dt):.2f}. "
            f"Mean PV NIS at fixes {np.nanmean(nis):.2f}. Shading shows pointwise 95% Gaussian references.",
        )
        axes = fig.subplots(3, 2, sharex="col", sharey="row")
        fig.subplots_adjust(hspace=0.18, wspace=0.1)
        low, high = chi2.ppf([0.025, 0.975], 6)
        for col, title in enumerate(["Opening detail", "Full descent under canopy"]):
            top = axes[0, col]
            top.set_title(title)
            top.step(t, dt, where="pre", color=_INK)
            top.set_xlim(
                0,
                min(t[-1], max(12.0, float(d["inflation_s"]) + 5))
                if col == 0
                else t[-1],
            )
            top.set_ylim(bottom=0)
            for ax, values in zip(axes[1:, col], [nees, nis], strict=True):
                ax.axhspan(low, high, color="#d1eee9")
                ax.axhline(6, color=_TEAL)
                ax.scatter(
                    t,
                    values,
                    s=10 if col == 0 else 4,
                    c=np.where((values < low) | (values > high), _ORANGE, _INK),
                )
                ax.set_ylim(bottom=0)
            axes[2, col].set_xlabel("Seconds from first canopy endpoint")
        for ax, label in zip(
            axes[:, 0], ["Interval · s", "PV NEES", "PV NIS"], strict=True
        ):
            ax.set_ylabel(label)
        self.save(fig, "canopy-consistency")

    def competition(self) -> None:
        d = self.data
        vector = np.char.startswith(d["modes"], "entry/cvac/")
        if not vector.any():
            return
        scalar = np.char.startswith(d["modes"], "entry/") & ~vector
        entry = d["phase"] == "entry"
        t = d["seconds"][entry]
        t = t - t[0]
        fig = self.page(
            "Scalar and vector aerodynamics",
            "Entry probabilities are unconditional. VTC coefficients are conditional on CVAC. Shading spans ±3σ including between-model spread.",
        )
        axes = fig.subplots(4, 1)
        fig.subplots_adjust(hspace=0.26)
        for mask, color, label in [(scalar, _TEAL, "CSAC"), (vector, _ORANGE, "CVAC")]:
            if not mask.any():
                continue
            for key, style in [("prior", "--"), ("posterior", "-")]:
                axes[0].plot(
                    t,
                    d[key][entry][:, mask].sum(axis=1),
                    style,
                    color=color,
                    label=f"{label} {key}",
                )
        axes[0].set_ylabel("Probability")
        axes[0].legend(ncols=4, fontsize=9, loc="upper left")
        w = d["posterior"][entry][:, vector]
        total = w.sum(axis=1, keepdims=True)
        w = np.divide(w, total, out=np.zeros_like(w), where=total > 0)
        for k, (ax, label) in enumerate(
            zip(axes[1:], ["V · axial", "T · transverse", "C · cross"], strict=True),
            start=5,
        ):
            values = np.nan_to_num(d["parameters"][entry][:, vector, k])
            spread = np.nan_to_num(d["parameter_std"][entry][:, vector, k])
            mean = (w * values).sum(axis=1)
            sigma = np.sqrt(
                (w * (spread**2 + (values - mean[:, None]) ** 2)).sum(axis=1)
            )
            mean[total[:, 0] == 0] = np.nan
            ax.fill_between(t, mean - 3 * sigma, mean + 3 * sigma, color="#f9dfc1")
            ax.plot(t, mean, color=_ORANGE)
            ax.set_ylabel(label + "\nm²/kg")
        for ax in axes:
            ax.set_xlim(0, t[-1])
            ax.grid(axis="y", alpha=0.2)
        axes[-1].set_xlabel("Seconds since first entry estimate")
        self.save(fig, "competition")

    def consistency(
        self, scores: np.ndarray, n: int, *, marginal: bool = False
    ) -> None:
        fig = self.page(
            (
                ("Marginal ANEES" if n > 1 else "Marginal NEES")
                if marginal
                else "Filter consistency"
            )
            + (f" across {n} flights" if n > 1 else " for one flight"),
            "Pointwise 95% Gaussian reference bands in teal. Orange marks values outside the band. Missing observations leave gaps.",
            trials=n,
        )
        fig.subplots_adjust(hspace=0.23)
        for i, (ax, label, df) in enumerate(
            zip(
                fig.subplots(5, 1),
                ["Position", "Velocity", "Angle", "Accel bias", "Gyro bias"]
                if marginal
                else ["PV NEES", "Angle NEES", "Joint NEES", "PV NIS", "Star NIS"],
                [3] * 5 if marginal else [6, 3, 15, 6, 3],
                strict=True,
            )
        ):
            low, high = chi2.ppf([0.025, 0.975], df * n) / n
            y = scores[:, i + 5 if marginal else i]
            ax.axhspan(low, high, color="#d1eee9")
            ax.axhline(df, color=_TEAL, lw=1)
            ax.scatter(
                self.data["seconds"] / 60,
                y,
                s=1.7,
                c=np.where((y < low) | (y > high), _ORANGE, _INK),
                rasterized=True,
            )
            self.timeline(
                ax,
                label
                if marginal
                else label.replace("NEES", "ANEES").replace("NIS", "ANIS")
                if n > 1
                else label,
                bottom=i == 4,
            )
            ax.set_ylim(0, None)
        self.save(
            fig,
            ("ensemble" if n > 1 else "consistency")
            + ("-marginals" if marginal else ""),
        )

    def covariance(self) -> None:
        d = self.data
        p = d["covariance"]
        scales = np.sqrt(p.diagonal(axis1=1, axis2=2))
        correlation = p / scales[:, :, None] / scales[:, None, :]
        fig = self.page(
            "State coupling at phase endpoints",
            "Top row shows signed covariance in SI units on a common symmetric log scale. Bottom row shows dimensionless correlation.",
        )
        fig.subplots_adjust(
            left=0.067, right=0.908, top=0.77, bottom=0.17, wspace=0.4, hspace=0.44
        )
        axes = fig.subplots(2, 5)
        ends = [np.flatnonzero(d["phase"] == s)[-1] for s in flight.Phase]
        limit = float(np.max(np.abs(p[ends])))
        for i, arr in enumerate([p, correlation]):
            for j, k in enumerate(ends):
                ax = axes[i, j]
                mesh = ax.imshow(
                    arr[k],
                    cmap="RdBu_r",
                    norm=SymLogNorm(1e-12, vmin=-limit, vmax=limit) if not i else None,
                    **({"vmin": -1.0, "vmax": 1.0} if i else {}),
                )
                for tick in (ax.set_xticks, ax.set_yticks):
                    tick([1, 4, 7, 10, 13], ["p", "v", "θ", "ba", "bg"], fontsize=9)
                if i == 0:
                    ax.set_title(d["phase"][k].title())
                if j == 0:
                    ax.set_ylabel(["Covariance", "Correlation"][i])
            bar = fig.colorbar(
                mesh, cax=fig.add_axes((0.93, 0.518 - 0.36 * i, 0.012, 0.23))
            )
            if i == 0:
                bar.set_ticks([-1.0, -1e-4, -1e-8, 0, 1e-8, 1e-4, 1.0])
            bar.ax.tick_params(labelsize=8)
        fig.text(
            0.067,
            0.087,
            "Each block contains X, Y, Z.     p   position      v   velocity      θ   local angle      ba   accelerometer bias      bg   gyro bias",
        )
        self.save(fig, "covariance")
        fig = self.page(
            "Numerical stability and innovation memory",
            "Eigenvalues use the original SI state scaling. Autocorrelation uses consecutive sensor readings within uninterrupted segments.",
        )
        ax = fig.add_subplot(211)
        ax.semilogy(d["seconds"] / 60, np.linalg.eigvalsh(p), lw=0.7)
        self.timeline(ax, "Eigenvalues of P")
        for i, key in enumerate(["pv_white", "star_white"]):
            ax = fig.add_subplot(223 + i)
            white = d[key]
            valid = np.isfinite(white[:, 0])
            if valid.sum() < 3:
                ax.text(
                    0.5,
                    0.5,
                    "Too few fixes for autocorrelation",
                    transform=ax.transAxes,
                    ha="center",
                )
                continue
            x = white[valid]
            x = x - x.mean(axis=0)
            times = d["seconds"][valid]
            segment = np.cumsum(
                np.r_[0, np.diff(times) > 1.5 * np.median(np.diff(times))]
            )
            for j in range(x.shape[1]):
                ac = []
                for lag in range(1, min(41, len(x))):
                    same = segment[:-lag] == segment[lag:]
                    if not same.any():
                        break
                    ac.append(
                        np.mean((x[:-lag, j] * x[lag:, j])[same])
                        / np.mean(x[:, j] ** 2)
                    )
                ax.plot(range(1, len(ac) + 1), ac, label=_LABELS[i * 6 + j], lw=1)
            band = 1.96 / np.sqrt(len(x))
            ax.axhspan(-band, band, color="#d1eee9", zorder=-1)
            ax.set(
                title=["PV innovations", "Star innovations"][i],
                xlabel="Lag in observations",
                ylabel="Autocorrelation",
            )
            ax.legend(ncols=3, fontsize=8)
        self.save(fig, "stability")


def render(
    paths: Sequence[Path],
    output: Path,
    *,
    rotations: Sequence[Path] = (),
    formats: Sequence[str] = ("png", "svg"),
) -> None:
    """Plot the first flight and add ensemble means for matching independent seeds."""
    if not paths:
        raise ValueError("supply a flight trace")
    data = _load(paths[0])
    average = _ensemble(data, paths[1:])
    if rotations:
        rotation_report.check_navigation(rotations[0], data)
    navigation = evaluate(paths[0]) if int(data["version"]) >= 4 else None
    output.mkdir(parents=True, exist_ok=True)
    with (
        rc_context(
            {
                "font.size": 10,
                "text.color": _INK,
                "axes.labelcolor": _INK,
                "axes.titlecolor": _INK,
                "axes.spines.top": False,
                "axes.spines.right": False,
                "axes.edgecolor": "#adc1cb",
                "xtick.color": "#4d6677",
                "ytick.color": "#4d6677",
                "legend.frameon": False,
                "lines.linewidth": 1.25,
            }
        ),
        PdfPages(output / "flight.pdf") as pdf,
    ):
        report = _Report(data, output, pdf, formats)
        report.overview()
        if navigation is not None:
            report.rotation_summary(navigation)
            (output / "navigation.json").write_text(
                dumps(asdict(navigation), indent=2, allow_nan=False) + "\n"
            )
            if len(paths) > 1:
                reports = {int(data["seed"]): navigation}
                for path in paths[1:]:
                    with np.load(path, allow_pickle=False) as other:
                        reports[int(other["seed"])] = evaluate(path)
                pairs = list(reports.items())
                for index in range(0, len(pairs), 6):
                    report.rotation_ensemble(dict(pairs[index : index + 6]))
                (output / "navigation-seeds.json").write_text(
                    dumps(
                        {str(k): asdict(v) for k, v in reports.items()},
                        indent=2,
                        allow_nan=False,
                    )
                    + "\n"
                )
        report.trajectory()
        report.powered()
        report.reconstruction()
        report.integration()
        report.errors()
        report.modes()
        report.competition()
        report.deployment()
        report.canopy_models()
        report.canopy_motion()
        report.canopy_consistency()
        report.parameters()
        single = _scores(data)
        report.consistency(single, 1)
        report.consistency(single, 1, marginal=True)
        report.covariance()
        if len(paths) > 1:
            report.consistency(average, len(paths))
            report.consistency(average, len(paths), marginal=True)
        if rotations:
            rotation_report.append_pages(
                rotations, pdf=pdf, output=output / "rotation", formats=formats
            )


def _main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("artifacts/plots"))
    parser.add_argument(
        "--rotation",
        type=Path,
        action="append",
        default=[],
        help="Append matched rotation study. Repeat for additional independent seeds.",
    )
    parser.add_argument("--pdf-only", action="store_true")
    args = parser.parse_args()
    render(
        args.paths,
        args.output,
        rotations=args.rotation,
        formats=() if args.pdf_only else ("png", "svg"),
    )


if __name__ == "__main__":
    _main()
