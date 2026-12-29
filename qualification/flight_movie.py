"""Render a time-compressed 3D flight replay from a coupled rotation archive."""

from argparse import ArgumentParser
from pathlib import Path

import numpy as np
from matplotlib.animation import FFMpegWriter
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d import Axes3D

from qualification.friendship import _R
from qualification.rotation_flight import Predictor
from quatops.numpy.hamilton.wxyz import boxminus, to_rotation_matrix

__all__ = ["render"]

_INK = "#10273d"
_CYAN = "#55dace"
_GOLD = "#ffbf69"
_WHITE = "#f0f6fa"
_DIM = "#acc5d6"


def _frames(phase: np.ndarray, count: int) -> np.ndarray:
    # Reserve equal screen time for each contiguous flight regime.
    cuts = np.flatnonzero(phase[1:] != phase[:-1]) + 1
    return np.concatenate(
        [
            np.linspace(group[0], group[-1], count, dtype=int)
            for group in np.split(np.arange(len(phase)), cuts)
        ]
    )


def render(
    directory: Path,
    predictor: Predictor = Predictor.GYRO,
    *,
    seconds_per_phase: int = 6,
) -> Path:
    """Save an MP4 with real sample timestamps and equal playback time per phase.

    Requires FFmpeg with libx264. Coordinates are inertial, with body axes
    drawn from active Hamilton wxyz rotations at each displayed sample.
    """
    if seconds_per_phase < 1:
        raise ValueError("expected positive seconds per phase")
    with np.load(directory / "sensors.npz", allow_pickle=False) as stream:
        if not stream.get("coupled", False):
            raise ValueError("replay requires rotation_flight --coupled")
        time = stream["seconds"]
        phase = stream["phase"]
        truth = stream["truth_pv"]
        attitude = stream["truth_wxyz"]
        altitude = stream["altitude"] / 1000
        stars = np.isfinite(stream["star_wxyz"][:, 0])
        gps = np.isfinite(stream["gps"][:, 0])
        label = f"{stream['profile']}    /    {predictor.value}    /    seed {stream['seed']}"
    with np.load(directory / f"{predictor}.npz", allow_pickle=False) as run:
        estimate = run["attitude_wxyz"]
        delta = truth - run["pv"]
        cov = run["pv_covariance"]
        angle_cov = run["angle_covariance"]
    frames = _frames(phase, seconds_per_phase * 20)
    fig = Figure(figsize=(12.8, 7.2), facecolor=_INK)
    fig.text(
        0.045,
        0.918,
        "FRIENDSHIP   /   Coupled navigation",
        size=19,
        color=_WHITE,
        weight="bold",
    )
    fig.text(0.045, 0.867, label, size=11, color=_DIM)
    clock = fig.text(0.955, 0.918, "", ha="right", size=16, weight="bold", color=_GOLD)
    status = fig.text(0.955, 0.867, "", ha="right", size=11, color=_WHITE)
    orbit = Axes3D(fig, (0.005, 0.305, 0.355, 0.535), facecolor=_INK)
    body = Axes3D(fig, (0.338, 0.305, 0.31, 0.535), facecolor=_INK)
    for ax in (orbit, body):
        fig.add_axes(ax)
        ax.set_axis_off()
        ax.set_proj_type("ortho")
        ax.set_box_aspect((1, 1, 1), zoom=1.35)
        ax.set(xlim=(-1.15, 1.15), ylim=(-1.15, 1.15), zlim=(-1.15, 1.15))
        ax.view_init(26, -68)
    u, v = np.meshgrid(np.linspace(0, 2 * np.pi, 41), np.linspace(0, np.pi, 21))
    orbit.plot_wireframe(
        np.cos(u) * np.sin(v),
        np.sin(u) * np.sin(v),
        np.cos(v),
        color="#487491",
        linewidth=0.5,
        alpha=0.6,
    )
    path = truth[:, :3] / _R
    orbit.plot(*path[::20].T, color=_DIM, lw=0.8, ls="--")
    (trail,) = orbit.plot([], [], [], color=_CYAN, lw=2)
    (dot,) = orbit.plot([], [], [], "o", color=_GOLD, ms=8)
    fig.text(
        0.18, 0.34, "Inertial trajectory   /   Earth radii", color=_DIM, ha="center"
    )
    fig.text(
        0.49,
        0.34,
        "Body XYZ   /   solid truth · dashed estimate",
        color=_DIM,
        ha="center",
    )
    axes = []
    for color, rotation, style, width in (
        (_CYAN, attitude, "-", 4),
        (_GOLD, estimate, "--", 2),
    ):
        matrices = to_rotation_matrix(rotation[frames])
        for j in range(3):
            (line,) = body.plot([], [], [], color=color, ls=style, lw=width)
            tag = body.text(
                0, 0, 0, "XYZ"[j] if style == "-" else "", color=_WHITE, weight="bold"
            )
            axes.append((line, tag, matrices[:, :, j]))

    def norm(values: np.ndarray) -> np.ndarray:
        return np.linalg.norm(values, axis=1)

    def spread(p: np.ndarray) -> np.ndarray:
        return np.sqrt(np.trace(p, axis1=1, axis2=2))

    charts = [
        (
            "Attitude",
            "°",
            np.rad2deg(norm(boxminus(attitude, estimate, frame="body"))),
            np.rad2deg(spread(angle_cov)),
        ),
        ("Position", "m", norm(delta[:, :3]), spread(cov[:, :3, :3])),
        ("Velocity", "m/s", norm(delta[:, 3:]), spread(cov[:, 3:, 3:])),
    ]
    cursors = []
    for j, (name, unit, error, sigma) in enumerate(charts):
        y = 0.65 - 0.235 * j
        panel = fig.add_axes((0.67, y, 0.28, 0.125), facecolor="#17354e")
        panel.plot(time / 60, error, color=_CYAN, lw=0.8)
        panel.plot(time / 60, sigma, color=_GOLD, lw=1)
        panel.tick_params(colors=_DIM, labelsize=8, length=0)
        panel.spines[:].set_visible(False)
        panel.set_xlim(0, time[-1] / 60)
        panel.set_ylim(bottom=0)
        fig.text(0.67, y + 0.14, name, color=_WHITE, weight="bold")
        value = fig.text(0.95, y + 0.14, "", ha="right", color=_CYAN)
        cursors.append((panel.axvline(0, color=_WHITE, lw=1), value, unit, error))
    fig.text(0.67, 0.102, "Error norm", color=_CYAN)
    fig.text(0.76, 0.102, "Predicted RMS", color=_GOLD)
    fig.text(0.95, 0.102, "Time (min)", color=_DIM, ha="right")
    fixes = fig.text(0.045, 0.22, "", size=14, color=_WHITE)
    fig.text(
        0.045, 0.15, "Synthetic flight   /   equal screen time per phase", color=_DIM
    )
    fig.text(
        0.045, 0.102, "Body axes shown at true scale. Small errors overlap.", color=_DIM
    )
    output = directory / f"{predictor.value}.mp4"
    writer = FFMpegWriter(
        fps=20, codec="libx264", extra_args=["-pix_fmt", "yuv420p", "-crf", "18"]
    )
    with writer.saving(fig, str(output), dpi=100):
        for k, i in enumerate(frames):
            clock.set_text(f"{phase[i].upper()}    T+{time[i]:,.1f} s")
            status.set_text(
                f"{altitude[i]:,.2f} km altitude    /    {np.linalg.norm(truth[i, 3:]):,.1f} m/s"
            )
            trail.set_data_3d(*path[: i + 1 : 10].T)
            dot.set_data_3d(*path[i : i + 1].T)
            for line, tag, points in axes:
                line.set_data_3d(*np.vstack((np.zeros(3), points[k])).T)
                tag.set_position_3d(1.1 * points[k])
            for cursor, value, unit, error in cursors:
                cursor.set_xdata([time[i] / 60] * 2)
                value.set_text(f"{error[i]:.3f} {unit}")
            readings = []
            for sensor, mask in (("GPS", gps), ("Star tracker", stars)):
                seen = np.flatnonzero(mask[: i + 1])
                age = (
                    f"{time[i] - time[seen[-1]]:.1f} s ago"
                    if len(seen)
                    else "awaiting fix"
                )
                readings.append(f"{sensor}   {age}")
            fixes.set_text("     /     ".join(readings))
            writer.grab_frame()
    return output


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument(
        "--predictor", type=Predictor, choices=list(Predictor), default=Predictor.GYRO
    )
    args = parser.parse_args()
    render(args.directory, args.predictor)
