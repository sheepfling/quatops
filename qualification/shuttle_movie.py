"""Animate the recorded stack and gliding orbiter in local downrange axes."""

from argparse import ArgumentParser
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

import numpy as np
from matplotlib.animation import FFMpegWriter
from matplotlib.axes import Axes
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_rgb
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.text import Text

from qualification._flight_geometry import unit
from qualification._shuttle_trace import Flight, norm
from qualification.shuttle import Phase
from quatops.numpy.hamilton.wxyz import from_xyzw, to_rotation_matrix

__all__ = ["render"]

_BG = "#091d30"
_TEXT = "#f4f9fd"
_DIM = "#a2bfce"
_HOT = "#ffbb68"
_AQUA = "#5ee0ce"
_FPS = 24
# Screen axes of an orthographic camera looking from starboard and above.
_VIEW = unit(np.array([0.47, -1.0, 0.40]))
_RIGHT = unit(np.cross([0.0, 0.0, 1.0], _VIEW))
_CAMERA = np.stack([_RIGHT, np.cross(_VIEW, _RIGHT), _VIEW])


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class _Mesh:
    faces: np.ndarray
    rgb: np.ndarray

    def draw(self, artist: PolyCollection, rotation: np.ndarray) -> None:
        v = self.faces @ rotation.T @ _CAMERA.T
        order = np.argsort(v[:, :, 2].mean(axis=1))
        normal = np.cross(v[:, 1] - v[:, 0], v[:, 3] - v[:, 0])
        normal /= np.maximum(norm(normal)[:, None], 1.0e-9)
        light = 0.58 + 0.42 * np.abs(normal @ unit(np.array([-0.26, 0.68, 0.8])))
        artist.set_verts(v[order, :, :2])
        artist.set_facecolor((self.rgb * light[:, None])[order])


def _mesh(phase: Phase, *, gear: bool = False) -> _Mesh:
    """Original schematic in body meters. Nose +X, starboard +Y, belly +Z."""
    faces = []
    colors = []
    dark = "#344b61"
    white = "#f6f8fa"

    def panel(vertices: np.ndarray, color: str) -> None:
        faces.append(vertices)
        colors.append(to_rgb(color))

    def shell(
        x: list[float],
        radius: list[float],
        *,
        y: float = 0.0,
        z: float = 0.0,
        color: str = white,
        belly: bool = False,
    ) -> None:
        a = np.linspace(0, 2 * np.pi, 13)
        rings = np.asarray(
            [
                np.column_stack(
                    [np.full_like(a, t), y + r * np.cos(a), z + r * np.sin(a)]
                )
                for t, r in zip(x, radius, strict=True)
            ]
        )
        for left, right in pairwise(rings):
            for j in range(len(a) - 1):
                shade = dark if belly and np.sin(a[j] + 0.25) > 0.45 else color
                panel(np.array([left[j], right[j], right[j + 1], left[j + 1]]), shade)

    shell(
        [-17, -15, -10, 9, 13, 18, 19],
        [0.1, 2.9, 2.8, 2.75, 2.4, 1.35, 0.1],
        belly=True,
    )
    shell([6, 9, 12, 14], [0.2, 1.7, 1.4, 0.1], z=-2.0)
    for side in [-1, 1]:
        # Double-delta wings, dark leading edge, windows and engine bells.
        wing = np.array(
            [[-14, 2, 1], [-13, 12, 1], [-8, 11.7, 1], [5, 2, 1]], dtype=float
        )
        wing[:, 1] *= side
        panel(wing, white)
        panel(
            np.array(
                [
                    [-8, 11.7 * side, 1],
                    [5, 2 * side, 1],
                    [10, 1.9 * side, 1],
                    [-8, 12 * side, 1],
                ]
            ),
            dark,
        )
        panel(
            np.array(
                [
                    [10, 1.6 * side, -2.7],
                    [12, 1.3 * side, -2.6],
                    [13, 0, -3],
                    [10, 0, -3.8],
                ]
            ),
            dark,
        )
        shell([-19, -16, -14], [1.1, 0.6, 1.0], y=side * 1.45, z=1.2, color=dark)
        shell([-16, -13, -7], [0.9, 1.25, 0.2], y=side * 2, z=-1.8)
    shell([-19, -16, -14], [1.1, 0.6, 1.0], z=-1.1, color=dark)
    panel(np.array([[-16, 0, -2], [-19, 0, -9], [-16, 0, -9], [-7, 0, -2]]), white)
    if phase in (Phase.BOOST, Phase.MAIN, Phase.TANK):
        shell(
            [-19, -17, 17, 24, 27], [0.5, 4.15, 4.15, 2.0, 0.1], z=7.0, color="#e28c46"
        )
    if phase == Phase.BOOST:
        for y in [-6.4, 6.4]:
            shell([-20, -18, 18, 23], [1.9, 1.85, 1.85, 0.1], y=y, z=7.0)
            shell([-22, -20], [2.1, 1.5], y=y, z=7.0, color=dark)
    if gear:
        for y in (0.0, -3.0, 3.0):
            x = 9.0 if y == 0.0 else -4.0
            panel(
                np.array(
                    [
                        [x - 0.18, y, 1],
                        [x + 0.18, y, 1],
                        [x + 0.2, y, 4],
                        [x - 0.2, y, 4],
                    ]
                ),
                white,
            )
            a = np.arange(9) * np.pi / 4
            for low, high in pairwise(a):
                panel(
                    np.array(
                        [
                            [x, y, 4.1],
                            [x + 0.7 * np.cos(low), y, 4.1 + 0.7 * np.sin(low)],
                            [x + 0.7 * np.cos(high), y, 4.1 + 0.7 * np.sin(high)],
                            [x, y, 4.1],
                        ]
                    ),
                    dark,
                )
    return _Mesh(faces=np.stack(faces), rgb=np.asarray(colors))


def _local(f: Flight, indices: np.ndarray) -> np.ndarray:
    """Map body into right-handed downrange, left and up without Euler angles."""
    left = np.cross(f.up, f.relative)
    horizontal = norm(left)
    # The near-vertical launch has no reliable course. Hold the first stable one.
    first = np.flatnonzero(horizontal > 10.0)[0]
    left[:first] = left[first]
    left = left[indices]
    up = f.up[indices]
    forward = np.cross(left, up)
    forward /= norm(forward)[:, None]
    axes = np.stack([forward, np.cross(up, forward), up], axis=1)
    return axes @ to_rotation_matrix(from_xyzw(f.attitude[indices]))


def _frames(f: Flight) -> np.ndarray:
    """Retain actual endpoints and give the short burns and flare screen time."""
    dwell = {
        Phase.BOOST: 5,
        Phase.MAIN: 4,
        Phase.TANK: 1,
        Phase.CLEARANCE: 1,
        Phase.ORBIT: 4,
        Phase.RETURN: 4,
        Phase.ENTRY: 8,
        Phase.ALIGNMENT: 4,
        Phase.APPROACH: 4,
        Phase.FLARE: 5,
    }
    start = 0
    frames = []
    for phase in Phase:
        stop = f.end(phase)
        frames.append(np.linspace(start, stop, _FPS * dwell.get(phase, 2), dtype=int))
        start = stop + 1
    return np.concatenate(frames)


def _surface(f: Flight, i: int, rotation: np.ndarray) -> list[np.ndarray]:
    """Near-ground schematic relative to the main gear, with a fixed strip."""
    up = f.up[i]
    strip = f.study.runway
    point = strip.project(f.position[i], f.time[i])
    velocity = f.relative[i] - up * (up @ f.relative[i])
    # Along-track and right axes of the strip in the display frame.
    forward = unit(velocity)
    left = np.cross(up, forward)
    axes = np.stack([forward, left, up])
    _, heading, right = strip.axes(f.time[i])
    tangent = axes @ heading
    side = axes @ right
    height = f.altitude[i] - (rotation @ [-4.0, 0.0, 4.8])[2]

    def pavement(start: float, end: float, width: float) -> np.ndarray:
        a = (start - point.along_m) * tangent - point.cross_m * side
        b = (end - point.along_m) * tangent - point.cross_m * side
        d = width * side / 2
        corners = np.array([a - d, b - d, b + d, a + d])
        corners[:, 2] = -height
        return (corners @ _CAMERA.T)[:, :2]

    pavement_start = max(0.0, point.along_m - 140)
    pavement_end = min(strip.length_m, point.along_m + 140)
    if pavement_start >= pavement_end or abs(point.cross_m) > strip.width_m / 2 + 140:
        return []
    return [pavement(pavement_start, pavement_end, w) for w in (strip.width_m, 0.6)]


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class _Chart:
    axes: Axes
    cursor: Line2D
    value: Text
    series: np.ndarray


def render(directory: Path) -> Path:
    """Write a silent MP4 from a completed replay. Requires FFmpeg with libx264."""
    with np.load(directory / "trace.npz", allow_pickle=False) as data:
        f = Flight.from_trace(data)
        error = data["error"]
        star = np.isfinite(data["star_nis"])
    last_fix = np.maximum.accumulate(np.where(star, f.time, -np.inf))
    frames = _frames(f)
    rotations = _local(f, frames)
    fig = Figure(figsize=(12.8, 7.2), facecolor=_BG)
    fig.text(
        0.05, 0.92, "QUATOPS   /   SPACE SHUTTLE", size=13, color=_AQUA, weight="bold"
    )
    fig.text(
        0.95,
        0.92,
        "SYNTHETIC FLIGHT     /     TIME COMPRESSED",
        ha="right",
        color=_DIM,
        size=10,
    )
    phase_text = fig.text(0.05, 0.811, "", size=23, color=_TEXT, weight="bold")
    clock = fig.text(0.95, 0.811, "", ha="right", size=21, color=_HOT, weight="bold")
    model = fig.add_axes((0.03, 0.197, 0.49, 0.593), facecolor=_BG, aspect="equal")
    model.set_axis_off()
    model.axhline(0, color="#2a4b60", lw=0.7, ls="--")
    model.axvline(0, color="#2a4b60", lw=0.7, ls="--")
    pavement = PolyCollection([], facecolors=["#406071", "#c1d3d8"], zorder=3)
    model.add_collection(pavement)
    artist = PolyCollection(
        [], edgecolors="face", linewidths=0.35, antialiased=True, zorder=4
    )
    model.add_collection(artist)
    detail = fig.text(
        0.05,
        0.175,
        "Local horizontal   /   downrange to the right",
        color=_DIM,
        size=10,
    )
    window = fig.text(0.05, 0.135, "", color=_DIM, size=10)
    link = fig.text(0.95, 0.14, "", ha="right", color=_AQUA, size=11)
    overall = fig.add_axes((0.05, 0.068, 0.9, 0.012), facecolor="#26475e")
    overall.set(xlim=(0, f.time[-1]), ylim=(0, 1), xticks=[], yticks=[])
    overall.spines[:].set_visible(False)
    elapsed = overall.axhline(0.5, color=_AQUA, lw=9)
    measurements = {
        "Altitude (km)": f.altitude / 1000,
        "Earth-relative speed (m/s)": f.speed,
        "Position error (m)": norm(error[:, :3]),
        "Attitude error (°)": np.rad2deg(norm(error[:, 6:9])),
    }
    charts = []
    time = f.time
    for i, (label, series) in enumerate(measurements.items()):
        bottom = 0.637 - 0.148 * i
        ax = fig.add_axes((0.555, bottom, 0.395, 0.092), facecolor="#122f46")
        ax.set_xlim(0, time[-1])
        ax.set_xticks([])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.plot(time, series, color=_AQUA, lw=0.9)
        ax.set_ylim(bottom=0.0)
        cursor = ax.axvline(0, color=_HOT, lw=1.75)
        fig.text(0.555, bottom + 0.102, label, color=_TEXT, weight="bold", size=10)
        value = fig.text(0.95, bottom + 0.102, "", ha="right", color=_HOT, size=11)
        charts.append(_Chart(axes=ax, cursor=cursor, value=value, series=series))
    output = directory / "shuttle.mp4"
    writer = FFMpegWriter(
        fps=_FPS, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "18"]
    )
    previous = None
    grouping = {
        Phase.BOOST: Phase.TANK,
        Phase.CLEARANCE: Phase.DEORBIT,
        Phase.RETURN: Phase.ALIGNMENT,
        Phase.APPROACH: Phase.FLARE,
    }
    titles = {
        Phase.BOOST: "Solids + main engines",
        Phase.MAIN: "Main engines",
        Phase.TANK: "Tank coast",
        Phase.CLEARANCE: "Tank separation",
        Phase.OMS1: "First orbital burn",
        Phase.OMS2: "Circularization",
        Phase.ORBIT: "Orbit and phasing",
        Phase.DEORBIT: "Deorbit burn",
        Phase.RETURN: "Return coast",
        Phase.ENTRY: "Lifting entry",
        Phase.ALIGNMENT: "Heading alignment",
        Phase.APPROACH: "Glide approach",
    }
    wheels = _mesh(Phase.FLARE, gear=True)
    with writer.saving(fig, str(output), dpi=100):
        for j, i in enumerate(frames):
            phase = Phase(f.phase[i])
            if phase != previous:
                mesh = _mesh(phase)
                scale = 30 if phase in (Phase.BOOST, Phase.MAIN, Phase.TANK) else 22
                model.set(xlim=(-scale * 1.42, scale * 1.42), ylim=(-scale, scale))
                if phase in grouping:
                    end = f.end(grouping[phase])
                    for chart in charts:
                        chart.axes.set_xlim(time[i], time[end])
                        chart.axes.set_ylim(0, 1.06 * chart.series[i : end + 1].max())
                    window.set_text(
                        f"Chart window   /   T+{time[i]:,.0f} to {time[end]:,.0f} s     ·     Full flight below"
                    )
                phase_text.set_text(titles.get(phase, phase.value).upper())
                previous = phase
            if phase == Phase.FLARE and f.altitude[i] < 40:
                mesh = wheels
                pavement.set_verts(_surface(f, i, rotations[j]))
            mesh.draw(artist, rotations[j])
            clock.set_text(f"T+{f.time[i]:,.1f} s")
            elapsed.set_xdata([0, f.time[i] / f.time[-1]])
            for chart in charts:
                chart.cursor.set_xdata([time[i], time[i]])
                chart.value.set_text(f"{chart.series[i]:,.3f}")
            link.set_text(
                f"Last star fix   ·   {time[i] - last_fix[i]:.1f} s ago"
                if np.isfinite(last_fix[i])
                else "Awaiting first star fix"
            )
            writer.grab_frame()
        c = f.contact
        phase_text.set_text(
            "TOUCHDOWN   /   ON STRIP" if c.on_runway else "CONTACT   /   MISSED STRIP"
        )
        detail.set_text(
            f"{c.along_m:,.0f} m along   ·   {c.cross_m:+,.1f} m cross-track   ·   {c.sink_m_s:.2f} m/s sink"
        )
        for _ in range(2 * _FPS):
            writer.grab_frame()
    return output


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    print(render(parser.parse_args().directory))
