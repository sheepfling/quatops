"""Preview the Shuttle flight or generate the full navigation report from a trace."""

from argparse import ArgumentParser
from collections.abc import Mapping
from dataclasses import dataclass
from math import degrees
from pathlib import Path
from typing import Self

import numpy as np
from matplotlib import rc_context
from matplotlib.axes import Axes
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.patches import Rectangle
from matplotlib.ticker import LogLocator, NullFormatter, StrMethodFormatter

from qualification._shuttle_trace import Flight, norm
from qualification.orbital import SPIN
from qualification.shuttle import Phase
from qualification.shuttle_study import Study, run
from qualification.winged import Touchdown
from quatops.numpy.hamilton.wxyz import from_xyzw, rotate

__all__ = ["preview", "render"]

_INK = "#132f47"
_SUB = "#506c80"
_BLUE = "#3168b1"
_TEAL = "#007a72"
_GOLD = "#c04b1a"
_GRID = "#d1dfe4"
_PAPER = "#f8fafb"


@dataclass(frozen=True, slots=True, kw_only=True)
class _Group:
    label: str
    color: str
    phases: tuple[Phase, ...]


_GROUPS = (
    _Group(label="Ascent", color=_GOLD, phases=(Phase.BOOST, Phase.MAIN, Phase.TANK)),
    _Group(
        label="Transfer",
        color=_SUB,
        phases=(Phase.CLEARANCE, Phase.OMS1, Phase.TRANSFER, Phase.OMS2),
    ),
    _Group(label="Orbit", color=_BLUE, phases=(Phase.ORBIT,)),
    _Group(
        label="Retro & coast", color="#82599a", phases=(Phase.DEORBIT, Phase.RETURN)
    ),
    _Group(
        label="Glide",
        color=_TEAL,
        phases=(Phase.ENTRY, Phase.ALIGNMENT, Phase.APPROACH, Phase.FLARE),
    ),
)


def _page(number: int, title: str, detail: str) -> Figure:
    fig = Figure(figsize=(12, 8), facecolor=_PAPER)
    fig.text(
        0.065,
        0.939,
        "QUATOPS     /     SHUTTLE     +     SYNTHETIC FLIGHT",
        color=_TEAL,
        weight="bold",
        size=10,
    )
    fig.text(0.945, 0.939, f"{number:02d}", ha="right", color=_SUB, size=11)
    fig.text(0.065, 0.876, title, size=23, weight="bold")
    fig.text(0.065, 0.839, detail, color=_SUB, size=11)
    return fig


def _plot(
    fig: Figure,
    left: float,
    bottom: float,
    width: float,
    height: float,
    title: str,
    label: str,
) -> Axes:
    ax = fig.add_axes((left, bottom, width, height))
    ax.set_title(title, loc="left", pad=9, weight="bold", fontsize=11)
    ax.set_xlabel(label, labelpad=5)
    ax.grid(axis="y", color=_GRID, linewidth=0.7)
    ax.set_axisbelow(True)
    ax.margins(x=0)
    return ax


def _overview(f: Flight) -> Figure:
    n = f.study.vehicle.plan.orbits
    fig = _page(
        1,
        "From the pad to the runway",
        f"{n} complete revolution{'s' if n != 1 else ''} plus phasing    /    {f.time[-1] / 60:.1f} min elapsed    /    {f.altitude.max() / 1000:.1f} km peak altitude    /    Unpowered after deorbit",
    )
    alt = _plot(
        fig,
        0.065,
        0.538,
        0.88,
        0.207,
        "Altitude above the spherical Earth  ·  km",
        "Minutes from liftoff",
    )
    launch = _plot(
        fig,
        0.065,
        0.119,
        0.385,
        0.283,
        "Ascent speed relative to Earth  ·  km/s",
        "Seconds from liftoff",
    )
    track = _plot(
        fig,
        0.545,
        0.119,
        0.4,
        0.283,
        "Ground track in rotating axes  ·  latitude (°)",
        "East longitude (°)",
    )
    longitude = (
        np.rad2deg(np.arctan2(f.up[:, 1], f.up[:, 0]) - SPIN * f.time) + 180
    ) % 360 - 180
    latitude = np.rad2deg(np.arcsin(f.up[:, 2]))
    for group in _GROUPS:
        indices = np.flatnonzero(np.isin(f.phase, [p.value for p in group.phases]))
        sl = slice(max(0, indices[0] - 1), indices[-1] + 1)
        x = f.time[sl] / 60
        h = f.altitude[sl] / 1000
        alt.plot(x, h, color=group.color, lw=2.4, label=group.label)
        alt.fill_between(x, h, color=group.color, alpha=0.095, rasterized=True)
        for section in np.split(
            indices, np.flatnonzero(np.abs(np.diff(longitude[indices])) > 180) + 1
        ):
            track.plot(longitude[section], latitude[section], color=group.color, lw=1.8)
    alt.legend(loc="lower center", ncols=len(_GROUPS), bbox_to_anchor=(0.55, 0.02))
    alt.set_xlim(left=0)
    alt.set_ylim(bottom=0, top=1.25 * f.altitude.max() / 1000)
    for stage, label in {
        Phase.OMS2: "Insertion",
        Phase.ORBIT: "Deorbit burn",
        Phase.RETURN: "Entry",
    }.items():
        j = f.end(stage)
        alt.scatter(f.time[j] / 60, f.altitude[j] / 1000, s=27, color=_INK, zorder=3)
        alt.annotate(
            label,
            (f.time[j] / 60, f.altitude[j] / 1000),
            xytext=(20, 10) if stage == Phase.RETURN else (0, 10),
            ha="center",
            textcoords="offset points",
            size=9,
        )
    stop = f.end(Phase.MAIN)
    launch.plot(f.time[: stop + 1], f.speed[: stop + 1] / 1000, color=_GOLD, lw=2.3)
    launch.set_xlim(left=0)
    launch.set_ylim(bottom=0, top=1.18 * f.speed[stop] / 1000)
    for phase, label in {Phase.BOOST: "Solids off", Phase.MAIN: "Main cutoff"}.items():
        j = f.end(phase)
        launch.axvline(f.time[j], ls="--", lw=0.85, color=_SUB)
        launch.scatter(
            f.time[j], f.speed[j] / 1000, s=27, color=_INK, zorder=3, clip_on=False
        )
        launch.annotate(
            f"{label}  ·  {f.time[j]:g} s\n{f.altitude[j] / 1000:.1f} km",
            (f.time[j], f.speed[j] / 1000),
            xytext=(-8, 0) if phase == Phase.MAIN else (7, 23),
            ha="right" if phase == Phase.MAIN else "left",
            textcoords="offset points",
            size=9,
        )
    track.scatter(
        longitude[0], latitude[0], s=94, color=_GOLD, zorder=4, label="Launch"
    )
    track.scatter(
        longitude[-1],
        latitude[-1],
        s=35,
        color=_INK,
        zorder=4,
        marker="x",
        label="Contact",
    )
    track.set(xlim=(-180, 180), ylim=(-46, 46), xticks=np.arange(-180, 181, 60))
    track.legend(loc="upper right", fontsize=8)
    fig.text(
        0.065,
        0.028,
        "Parallel solids and main engines     /     Tank release     /     Two orbital burns     /     Free fall     /     Retrograde burn     /     Lifting entry",
        color=_SUB,
        size=10,
    )
    return fig


def _glide(f: Flight, *, error: np.ndarray | None = None) -> Figure:
    c = f.contact
    verdict = "On strip" if c.on_runway else "Missed strip"
    fig = _page(
        2,
        "Lifting entry and final approach",
        f"{verdict}    /    {c.along_m:,.0f} m along    /    {c.cross_m:+,.1f} m cross-track    /    {c.ground_speed_m_s:.1f} m/s ground speed    /    {c.sink_m_s:.2f} m/s sink",
    )
    entry = _plot(
        fig,
        0.065,
        0.523,
        0.393,
        0.226,
        "Airspeed  ·  km/s",
        "Minutes since entry interface",
    )
    bank = _plot(
        fig,
        0.553,
        0.523,
        0.392,
        0.226,
        "Bank and angle of attack  ·  °",
        "Minutes since entry interface",
    )
    profile = _plot(
        fig,
        0.065,
        0.123,
        0.393,
        0.255,
        "Final approach  ·  altitude (m)",
        "Along runway from threshold (km)",
    )
    strip = _plot(
        fig,
        0.553,
        0.123,
        0.392,
        0.255,
        "Ground track  ·  right of centerline (m)",
        "Along runway from threshold (km)",
    )
    start = f.end(Phase.RETURN)
    lower = f.end(Phase.ENTRY)
    sl = slice(start, None)
    minutes = (f.time[sl] - f.time[start]) / 60
    entry.plot(minutes, f.speed[sl] / 1000, color=_TEAL, lw=2)
    entry.set_ylim(bottom=0)
    forward = f.relative[sl] / f.speed[sl, None]
    right = np.cross(forward, f.up[sl])
    right /= norm(right)[:, None]
    normal = np.cross(right, forward)
    attitude = from_xyzw(f.attitude[sl])
    wing = rotate(attitude, [0.0, 1.0, 0.0])
    nose = rotate(attitude, [1.0, 0.0, 0.0])
    angle = np.arctan2(-np.sum(wing * normal, axis=1), np.sum(wing * right, axis=1))
    bank.plot(minutes, np.rad2deg(angle), label="Bank", color=_BLUE, lw=1.6)
    bank.plot(
        minutes,
        np.rad2deg(np.arccos(np.clip(np.sum(nose * forward, axis=1), -1, 1))),
        label="Incidence",
        color=_GOLD,
        lw=1.4,
    )
    bank.legend(ncols=2, loc="lower right", fontsize=8)
    for ax in (entry, bank):
        ax.axvline((f.time[lower] - f.time[start]) / 60, color=_SUB, ls="--", lw=0.9)
    runway = f.study.runway
    end = slice(f.end(Phase.ALIGNMENT), None)
    course = [
        runway.project(p, t) for p, t in zip(f.position[end], f.time[end], strict=True)
    ]
    x = np.array([a.along_m for a in course]) / 1000
    profile.plot(x, f.altitude[end], color=_TEAL, lw=2.2)
    j = f.end(Phase.APPROACH) - end.start
    profile.scatter(x[j], f.altitude[end][j], s=30, color=_GOLD, zorder=4)
    profile.annotate(
        "Flare",
        (x[j], f.altitude[end][j]),
        xytext=(8, 10),
        textcoords="offset points",
        size=9,
    )
    profile.set_ylim(bottom=0)
    strip.add_patch(
        Rectangle(
            (0, -runway.width_m / 2),
            runway.length_m / 1000,
            runway.width_m,
            facecolor=_GRID,
            edgecolor=_SUB,
            lw=0.7,
        )
    )
    strip.axhline(0, color=_SUB, ls="--", lw=0.8)
    if error is not None:
        estimated = [
            runway.project(p, t)
            for p, t in zip(f.position[end] - error[end, :3], f.time[end], strict=True)
        ]
        strip.plot(
            [a.along_m / 1000 for a in estimated],
            [a.cross_m for a in estimated],
            color=_BLUE,
            label="Estimated",
            alpha=0.75,
            lw=1,
        )
    strip.plot(x, [a.cross_m for a in course], color=_TEAL, lw=1.5, label="Truth")
    strip.scatter(
        c.along_m / 1000, c.cross_m, color=_GOLD, s=36, zorder=5, label="Contact"
    )
    strip.legend(ncols=3, fontsize=8, loc="lower left")
    for ax in (profile, strip):
        ax.axvline(0, color=_SUB, lw=0.85, ls=":")
        ax.margins(x=0.035, y=0.16)
    fig.text(
        0.065,
        0.028,
        f"Dashed verticals mark terminal guidance. The fixed strip is {runway.length_m:,.0f} × {runway.width_m:.1f} m. Heading error {c.heading_error_deg:+.2f}°. First contact ends the simulation.",
        color=_SUB,
        size=10,
    )
    return fig


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class _Bins:
    """Elapsed-time averages for states and per-fix averages for innovations."""

    time: np.ndarray
    index: np.ndarray
    dt: np.ndarray

    @classmethod
    def group(cls, f: Flight, dt: np.ndarray) -> Self:
        index = np.ceil(f.time / 30).astype(int) - 1
        return cls(time=np.arange(index[-1] + 1) * 0.5 + 0.25, index=index, dt=dt)

    def mean(self, x: np.ndarray, *, fixes: bool = False) -> np.ndarray:
        valid = np.isfinite(x)
        weight = valid if fixes else valid * self.dt
        count = np.bincount(self.index, weights=weight)
        total = np.bincount(self.index, weights=np.where(valid, x * weight, 0.0))
        return np.divide(total, count, out=np.full_like(total, np.nan), where=count > 0)


def _navigation(f: Flight, d: Mapping[str, np.ndarray]) -> Figure:
    cfg = f.study.sensors
    fig = _page(
        3,
        "Joint navigation errors",
        f"{cfg.profile}    /    {cfg.hz} Hz    /    {len(f.time):,} IMU intervals    /    {np.isfinite(d['pv_nis']).sum():,} GPS and {np.isfinite(d['star_nis']).sum():,} tracker fixes    /    Seed {f.study.seed}",
    )
    b = _Bins.group(f, d["dt"])

    def panel(
        left: float,
        bottom: float,
        title: str,
        errors: np.ndarray,
        *,
        start: int | None = None,
        scale: float = 1.0,
    ) -> None:
        squared = norm(errors) ** 2 * scale**2
        rms = np.sqrt(np.average(squared, weights=b.dt))
        ax = _plot(
            fig, left, bottom, 0.396, 0.145, f"{title}    /    {rms:.3g} RMS", ""
        )
        ax.plot(b.time, np.sqrt(b.mean(squared)), color=_TEAL, lw=1.35)
        if start is not None:
            variance = d["variance"][:, start : start + 3].sum(axis=1)
            ax.plot(b.time, np.sqrt(b.mean(variance)) * scale, color=_GOLD, lw=1.25)
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(
            LogLocator(subs=(1.0, 2.0, 5.0) if start == 0 else (1.0,))
        )
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.set_xlim(0, f.time[-1] / 60)

    panel(0.065, 0.608, "Position  ·  m", d["error"][:, :3], start=0)
    panel(0.548, 0.608, "Velocity  ·  m/s", d["error"][:, 3:6], start=3)
    panel(0.065, 0.362, "Acceleration  ·  m/s²", d["acceleration_error"])
    panel(
        0.548, 0.362, "Attitude  ·  °", d["error"][:, 6:9], start=6, scale=degrees(1.0)
    )
    imm = _plot(
        fig,
        0.065,
        0.118,
        0.879,
        0.145,
        "IMM posterior probability",
        "Minutes from liftoff",
    )
    for name, column, color in zip(
        d["modes"], d["posterior"].T, [_BLUE, _GOLD], strict=True
    ):
        imm.plot(f.time / 60, column, label=str(name), color=color, lw=1.35)
    imm.set_ylim(-0.04, 1.06)
    imm.legend(ncols=2, loc="lower right", bbox_to_anchor=(1, 1))
    fig.text(
        0.065,
        0.025,
        "30 s bins    /    Teal is measured vector RMS. Orange is predicted RMS from covariance. Accelerations are pre-correction estimates.",
        color=_SUB,
        size=10,
    )
    return fig


def _consistency(f: Flight, d: Mapping[str, np.ndarray]) -> Figure:
    gate = f.study.star_min_altitude_m / 1000
    fig = _page(
        4,
        "Tracking through loss of star fixes",
        f"Tracker altitude gate at {gate:g} km    /    Shading marks time below the gate    /    Attitude error in the local body frame",
    )
    start = f.end(Phase.RETURN)
    last = slice(start, None)
    since = (f.time[last] - f.time[start]) / 60
    low = f.altitude[last] < f.study.star_min_altitude_m
    for i, label in enumerate("XYZ"):
        ax = _plot(
            fig,
            0.065,
            0.624 - 0.213 * i,
            0.399,
            0.133,
            f"Local {label} error  ·  °",
            "Minutes since entry interface" if i == 2 else "",
        )
        ax.fill_between(
            since,
            0,
            1,
            where=low,
            transform=ax.get_xaxis_transform(),
            color=_GRID,
            alpha=0.38,
        )
        envelope = np.rad2deg(2 * np.sqrt(d["variance"][last, 6 + i]))
        ax.fill_between(
            since, -envelope, envelope, color=_BLUE, alpha=0.16, lw=0, rasterized=True
        )
        ax.axhline(0, color=_SUB, lw=0.7)
        ax.plot(since, np.rad2deg(d["error"][last, 6 + i]), color=_TEAL, lw=1)
    b = _Bins.group(f, d["dt"])
    sensors = f.study.navigation.sensors
    gps_dimension = 3 * sum(
        std is not None for std in (sensors.position_std, sensors.velocity_std)
    )
    for i, metric in enumerate(["nees", "nis"]):
        label = (
            "State consistency  ·  NEES / dimension"
            if not i
            else "Fix consistency  ·  NIS / dimension"
        )
        ax = _plot(
            fig, 0.555, 0.542 - i * 0.388, 0.391, 0.215, label, "Minutes from liftoff"
        )
        ax.axhline(1, ls="--", lw=0.85, color=_SUB)
        for key in ("pv", "star" if i else "attitude"):
            name = {
                "pv": "GPS" if i else "PV",
                "star": "Tracker",
                "attitude": "Attitude",
            }[key]
            dim = 3
            if key == "pv":
                dim = gps_dimension if metric == "nis" else 6
            color = _BLUE if key == "pv" else _GOLD
            x = d[f"{key}_{metric}"]
            values = b.mean(x, fixes=bool(i))
            good = np.isfinite(x)
            if np.any(good):
                mean = np.average(x[good], weights=None if i else b.dt[good])
                ax.plot(
                    b.time,
                    values / dim,
                    color=color,
                    lw=1.1,
                    label=f"{name}   {mean:.2f} / {dim}",
                )
        ax.set(xlim=(0, f.time[-1] / 60), ylim=(0, None))
        if ax.lines[1:]:
            ax.set_ylim(top=ax.get_ylim()[1] * 1.24)
            ax.legend(ncols=2, fontsize=8, loc="upper right")
        else:
            ax.text(0.5, 0.5, "No fixes", ha="center", transform=ax.transAxes)
    fig.text(
        0.065,
        0.028,
        "Blue bands show ±2σ per axis. Right panels show 30 s averages. Dashed lines mark 1.0. Legends give the raw mean and dimension.",
        color=_SUB,
        size=10,
    )
    return fig


def _write(
    f: Flight, directory: Path, data: Mapping[str, np.ndarray] | None = None
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    with (
        rc_context(
            {
                "font.size": 9.5,
                "text.color": _INK,
                "axes.titlecolor": _INK,
                "axes.labelcolor": _SUB,
                "axes.spines.top": False,
                "axes.spines.right": False,
                "axes.edgecolor": _GRID,
                "xtick.color": _SUB,
                "ytick.color": _SUB,
                "legend.frameon": False,
                "axes.facecolor": _PAPER,
            }
        ),
        PdfPages(directory / "flight.pdf") as pdf,
    ):

        def save(fig: Figure, name: str) -> None:
            pdf.savefig(fig, dpi=150)
            fig.savefig(directory / f"{name}.png", dpi=150)
            fig.clear()

        save(_overview(f), "flight")
        save(_glide(f, error=data["error"] if data is not None else None), "landing")
        if data is not None:
            save(_navigation(f, data), "navigation")
            save(_consistency(f, data), "consistency")


def preview(study: Study, output: Path) -> Touchdown:
    """Sample the continuous solution at 2 Hz for two flight pages without an IMU replay."""
    points = list(study.vehicle(2))
    f = Flight.measure(
        study,
        time=np.asarray([p.seconds for p in points]),
        phase=np.asarray([p.phase.value for p in points]),
        position=np.asarray([p.position for p in points]),
        velocity=np.asarray([p.velocity for p in points]),
        attitude=np.asarray([p.attitude.as_quat() for p in points]),
    )
    _write(f, output)
    (output / "study.json").write_text(
        study.model_dump_json(indent=2) + "\n", encoding="utf-8"
    )
    return f.contact


def render(directory: Path) -> Touchdown:
    """Regenerate a report from the recorded trajectory, settings and filter diagnostics."""
    with np.load(directory / "trace.npz", allow_pickle=False) as trace:
        data = dict(trace)
    f = Flight.from_trace(data)
    _write(f, directory, data)
    return f.contact


def _main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Directory for this study")
    parser.add_argument("--config", type=Path, help="Start from a study.json document")
    parser.add_argument(
        "--refit",
        action="store_true",
        help="Fit the simulated coast duration and first reversal offline before the run",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--preview",
        action="store_true",
        help="Only integrate flight dynamics and render the two flight pages",
    )
    mode.add_argument(
        "--plots-only",
        action="store_true",
        help="Regenerate from the existing trace.npz",
    )
    args = parser.parse_args()
    if args.plots_only:
        if args.config or args.refit:
            parser.error("--plots-only uses the settings embedded in trace.npz")
        contact = render(args.output)
    else:
        study = (
            Study.model_validate_json(args.config.read_bytes())
            if args.config
            else Study()
        )
        if args.refit:
            study = study.refit()
            plan = study.vehicle.plan
            print(
                f"Fitted coast {plan.phasing_s:.6f} s, first reversal {plan.approach.first_reversal_m_s:.6f} m/s"
            )
        if args.preview:
            contact = preview(study, args.output)
        else:
            run(study, output=args.output)
            contact = render(args.output)
    verdict = "ON STRIP" if contact.on_runway else "MISS"
    print(
        f"{verdict} at T+{contact.seconds:.1f} s    {contact.along_m:,.1f} m along    {contact.cross_m:+,.1f} m cross-track    {contact.ground_speed_m_s:.1f} m/s ground speed"
    )
    print(args.output / "flight.pdf")


if __name__ == "__main__":
    _main()
