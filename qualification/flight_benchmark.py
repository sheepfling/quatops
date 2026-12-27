"""Paired filter comparisons from checkpointed coupled Friendship captures."""

from argparse import ArgumentParser
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from json import dumps
from math import sqrt
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.figure import Figure
from matplotlib.transforms import Bbox

from qualification import friendship_imu as replay
from qualification._preintegration import statistics
from qualification.friendship_bank import _Launch
from qualification.rotation_flight import Predictor, _scale, _Strapdown
from quatops.python import hamilton
from quatops_estimation import eskf, filtering
from quatops_estimation.filtering import MotionAlgorithm, RootState
from quatops_estimation.imm import Bank, Mode

__all__ = ["compare"]


@dataclass(frozen=True, slots=True, kw_only=True)
class _Method:
    name: str
    rule: MotionAlgorithm = "ekf"
    root: bool = False
    rotation: Predictor = Predictor.GYRO


_METHODS = (
    *(
        _Method(name=rule + (" root" if root else ""), rule=rule, root=root)
        for rule in ("ekf", "ckf", "ukf", "hybrid")
        for root in (False, True)
    ),
    _Method(name="independent"),
    _Method(name="imm"),
    *(_Method(name=k.value, rotation=k) for k in Predictor if k != Predictor.GYRO),
)


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class _Window:
    name: str
    profile: str
    seed: int
    corrected: bool
    prior: eskf.State
    time: np.ndarray
    dt: np.ndarray
    gyro: np.ndarray
    force: np.ndarray
    gps: np.ndarray
    star: np.ndarray
    attitude: np.ndarray
    pv: np.ndarray
    outage: np.ndarray
    scale: np.ndarray


def _windows(
    directory: Path, *, tail_s: float = 10.0, only: str | None = None
) -> list[_Window]:
    with np.load(directory / "gyro.npz", allow_pickle=False) as ctrl:
        if "checkpoint_stride" not in ctrl or not len(ctrl["checkpoint_state"]):
            raise ValueError("regenerate a coupled rotation_flight with checkpoints")
        stride = int(ctrl["checkpoint_stride"])
        means = ctrl["checkpoint_state"]
        cov = ctrl["checkpoint_covariance"]
        corrected = bool(ctrl["correct_gain"])
    with np.load(directory / "sensors.npz", allow_pickle=False) as stream:
        data = dict(stream)
    time = data["seconds"]
    profile = str(data["profile"])
    scale = _scale(profile, corrected)
    stars = np.flatnonzero(np.isfinite(data["star_wxyz"][:, 0]))
    chute = np.flatnonzero(data["phase"] == "chute")
    entry = np.flatnonzero(data["phase"] == "entry")
    if not len(stars) or not len(chute) or not len(entry):
        raise ValueError("expected tracker acquisition, entry and canopy deployment")
    windows = []
    for name, event in (
        ("acquisition", stars[0]),
        ("entry", entry[0]),
        ("deployment", chute[0]),
    ):
        if only is not None and name != only:
            continue
        checkpoint = int(np.searchsorted(time, time[event] - 5)) // stride
        start = checkpoint * stride
        end = int(np.searchsorted(time, time[event] + tail_s))
        if time[start] > time[event] - 4 or end == len(time):
            raise ValueError("insufficient history around event")
        sl = slice(start, end)
        v = means[checkpoint]
        initial = eskf.State(
            position=tuple(v[:3]),
            velocity=tuple(v[3:6]),
            attitude=tuple(v[6:10]),
            accel_bias=tuple(v[10:13]),
            gyro_bias=tuple(v[13:]),
            covariance=cov[checkpoint],
        )
        t = time[sl]
        windows.append(
            _Window(
                name=name,
                profile=profile,
                seed=int(data["seed"]),
                corrected=corrected,
                prior=initial,
                time=t,
                dt=data["dt"][sl],
                gyro=data["gyro"][sl] * scale[3:],
                force=data["force"][sl] * scale[:3],
                gps=data["gps"][sl],
                star=data["star_wxyz"][sl],
                attitude=data["truth_wxyz"][sl],
                pv=data["truth_pv"][sl],
                outage=(t >= time[event] - 2) & (t < time[event] + 1),
                scale=scale,
            )
        )
    return windows


def _separate(state: eskf.State) -> eskf.State:
    # Remove only the coupling between (p, v, ba) and (attitude, bg).
    p = state.covariance.copy()
    pv = [0, 1, 2, 3, 4, 5, 9, 10, 11]
    rotation = [6, 7, 8, 12, 13, 14]
    p[np.ix_(pv, rotation)] = 0
    p[np.ix_(rotation, pv)] = 0
    return replace(state, covariance=p)


@dataclass(frozen=True, slots=True, kw_only=True)
class _Score:
    method: str
    attitude_deg: float
    position_m: float
    velocity_m_s: float
    event_angle_deg: float
    attitude_nees: float
    median_us: float
    p95_us: float
    min_correlation_eigenvalue: float
    max_symmetry_error: float


def _predict[T: (eskf.State, RootState)](
    state: T,
    model: eskf.SpecificForce,
    held: np.ndarray,
    dt: float,
    gyro: float,
    gw: float,
    aw: float,
    rule: MotionAlgorithm,
) -> T:
    return filtering.predict(
        state,
        model=model,
        gyro=held,
        dt=dt,
        gyro_std=gyro / dt,
        gyro_walk_std=gw / sqrt(dt),
        accel_walk_std=aw / sqrt(dt),
        algorithm=rule,
    )


def _correct[T: (eskf.State, RootState)](
    state: T, gps: np.ndarray, star: np.ndarray
) -> T:
    if np.isfinite(gps[0]):
        state = filtering.observe_position(state, gps[:3], std=3.0)
        state = filtering.observe_velocity(state, gps[3:], std=0.15)
    if np.isfinite(star[0]):
        state = filtering.observe_attitude(
            state, tuple(star), std=replay._Aiding.star_std
        )
    return state


def _run(
    w: _Window,
    method: _Method,
    *,
    dropout: bool,
    on_step: Callable[[eskf.State], None] | None = None,
) -> _Score:
    state: eskf.State | RootState = w.prior
    law = method.rotation.law()
    if law is not None:
        state = law.initialize(
            w.prior,
            rate=(0.0, 0.0, 0.0),
            acceleration=(0.0, 0.0, 0.0) if law.estimates_acceleration else None,
            prior=0.01 * np.eye(6 if law.estimates_acceleration else 3),
        )
    elif method.root:
        state = RootState.from_state(w.prior)
    elif method.name == "independent":
        state = _separate(w.prior)
    bank: Bank | None = None
    transition = np.array([[0.98, 0.02], [0.18, 0.82]])
    cost = np.empty(len(w.dt))
    errors = np.empty((len(w.dt), 4))
    minimum = 1.0
    symmetry = 0.0
    held = w.gyro[0]
    for i, dt in enumerate(w.dt):
        missing = dropout and w.outage[i]
        if not missing:
            held = w.gyro[i]
        q = (
            statistics(w.profile, round(float(dt), 12)).joint.diagonal()
            * np.tile(w.scale, 2) ** 2
        )
        # Same isotropic noise approximation in every formulation.
        accel, gyro, aw, gw = np.sqrt(q.reshape(4, 3).mean(axis=1))
        gps = w.gps[i]
        star = w.star[i]
        start = perf_counter_ns()
        base = state.point if isinstance(state, RootState) else state
        mid = np.asarray(base.position) + 0.5 * dt * np.asarray(base.velocity)
        gravity = tuple(replay._gravity(mid))
        force = tuple(w.force[i])
        model = (
            _Launch(accel=force, gravity=gravity, accel_std=accel / dt)
            if law is None
            else _Strapdown(accel=force, gravity=gravity, accel_std=accel / dt)
        )
        if method.name == "imm":
            rough = replace(model, accel_std=10 * model.accel_std)
            if bank is None:
                bank = Bank(
                    modes=(
                        Mode(
                            name="nominal", state=w.prior, probability=0.9, model=model
                        ),
                        Mode(name="rough", state=w.prior, probability=0.1, model=rough),
                    )
                )
            else:
                bank = replace(
                    bank,
                    modes=(
                        replace(bank.modes[0], model=model),
                        replace(bank.modes[1], model=rough),
                    ),
                )
            bank = bank.predict(
                transition=transition,
                gyro=held,
                dt=dt,
                gyro_std=gyro / dt,
                gyro_walk_std=gw / sqrt(dt),
                accel_walk_std=aw / sqrt(dt),
            )
            if np.isfinite(gps[0]):
                bank = bank.observe_position(gps[:3], std=3.0).observe_velocity(
                    gps[3:], std=0.15
                )
            if np.isfinite(star[0]):
                bank = bank.observe_attitude(tuple(star), std=replay._Aiding.star_std)
            state = bank.estimate()
        elif isinstance(state, RootState):
            predicted = _predict(state, model, held, dt, gyro, gw, aw, method.rule)
            state = _correct(predicted, gps, star)
        else:
            if law is None:
                state = _predict(state, model, held, dt, gyro, gw, aw, method.rule)
                if method.name == "independent":
                    state = _separate(state)
            else:
                if missing:
                    state = law.predict(
                        state,
                        model=model,
                        dt=dt,
                        gyro_walk_std=gw / sqrt(dt),
                        accel_walk_std=aw / sqrt(dt),
                    )
                else:
                    state = law.predict_increment(
                        state,
                        model=model,
                        dt=dt,
                        delta_angle=tuple(dt * held),
                        gyro_noise=np.diag(np.repeat([gyro**2, gw**2], 3)),
                        accel_walk_std=aw / sqrt(dt),
                    ).state
            state = _correct(state, gps, star)
        cost[i] = (perf_counter_ns() - start) / 1000
        post = state.full() if isinstance(state, RootState) else state
        if on_step is not None:
            on_step(post)
        p = post.covariance
        np.linalg.cholesky(p)
        sigma = np.sqrt(p.diagonal())
        minimum = min(minimum, float(np.linalg.eigvalsh(p / np.outer(sigma, sigma))[0]))
        symmetry = max(symmetry, float(np.max(np.abs(p - p.T))))
        angle = np.asarray(
            hamilton.boxminus(tuple(w.attitude[i]), post.attitude, frame="body")
        )
        errors[i] = [
            np.linalg.norm(np.rad2deg(angle)),
            np.linalg.norm(w.pv[i, :3] - post.position),
            np.linalg.norm(w.pv[i, 3:] - post.velocity),
            angle @ np.linalg.solve(p[6:9, 6:9], angle),
        ]
    rms = np.sqrt(np.average(errors[:, :3] ** 2, axis=0, weights=w.dt))
    return _Score(
        method=method.name,
        attitude_deg=float(rms[0]),
        position_m=float(rms[1]),
        velocity_m_s=float(rms[2]),
        event_angle_deg=float(
            np.sqrt(np.average(errors[w.outage, 0] ** 2, weights=w.dt[w.outage]))
        ),
        attitude_nees=float(np.average(errors[:, 3], weights=w.dt)),
        median_us=float(np.median(cost)),
        p95_us=float(np.percentile(cost, 95)),
        min_correlation_eigenvalue=minimum,
        max_symmetry_error=symmetry,
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class _Case:
    seed: int
    window: str
    start_s: float
    end_s: float
    event_start_s: float
    event_stop_s: float
    gyro_dropout: bool
    steps: int
    scores: list[_Score]


def _report(cases: list[_Case], reference: _Window, output: Path) -> None:
    with PdfPages(output / "benchmark.pdf") as pdf:
        for name in dict.fromkeys(c.window for c in cases):
            subset = [c for c in cases if c.window == name]
            fig = Figure(figsize=(13, 8))
            fig.text(
                0.05,
                0.92,
                f"Filter selection   /   {reference.profile}   /   {name}",
                size=19,
                weight="bold",
                color="#17354e",
            )
            fig.text(
                0.05,
                0.862,
                f"{len(subset) // 2} seeds   ·   {subset[0].start_s:.1f}–{subset[0].end_s:.1f} s   ·   nominal gain correction {'on' if reference.corrected else 'off'}   ·   matched IMU, GPS and tracker samples",
            )
            rows = []
            for idx, method in enumerate(_METHODS):
                normal = [c.scores[idx] for c in subset if not c.gyro_dropout]
                gaps = [c.scores[idx] for c in subset if c.gyro_dropout]
                rows.append(
                    [
                        method.name,
                        f"{np.median([s.median_us for s in normal]):.0f}",
                        f"{np.median([s.p95_us for s in normal]):.0f}",
                        f"{np.mean([s.attitude_deg**2 for s in normal]) ** 0.5:.5f}",
                        f"{np.mean([s.position_m**2 for s in normal]) ** 0.5:.4f}",
                        f"{np.mean([s.velocity_m_s**2 for s in normal]) ** 0.5:.5f}",
                        f"{np.mean([s.attitude_nees for s in normal]):.2f}",
                        f"{min(s.min_correlation_eigenvalue for s in normal + gaps):.2e}",
                        f"{np.mean([s.event_angle_deg**2 for s in normal]) ** 0.5:.4f}",
                        f"{np.mean([s.event_angle_deg**2 for s in gaps]) ** 0.5:.4f}",
                    ]
                )
            ax = fig.add_axes((0.045, 0.235, 0.91, 0.565))
            ax.axis("off")
            table = ax.table(
                cellText=rows,
                colLabels=[
                    "Method",
                    "µs p50",
                    "µs p95",
                    "Angle °",
                    "Pos m",
                    "Vel m/s",
                    "NEES",
                    "Min eig",
                    "Event °",
                    "Gap °",
                ],
                colWidths=[0.19] + [0.09] * 9,
                cellLoc="center",
                bbox=Bbox.unit(),
            )
            table.auto_set_font_size(False)
            table.set_fontsize(10)
            for (row, col), cell in table.get_celld().items():
                cell.set_edgecolor("white")
                cell.set_facecolor(
                    "#17354e"
                    if row == 0
                    else "#d8f0ed"
                    if col >= 8
                    else "#eef3f7"
                    if row % 2
                    else "#f8fafa"
                )
                cell.set_text_props(color="white" if row == 0 else "#17354e")
            fig.text(
                0.05,
                0.16,
                "Clean window    /    Median per-seed step timings, RMS errors and mean attitude NEES (reference 3). Hybrid samples 6 of 15 dimensions.",
            )
            fig.text(
                0.05,
                0.108,
                "Event and gap    /    Attitude RMS over the same three seconds with gyro present and withheld. GPS and star schedules remain unchanged.",
            )
            fig.text(
                0.05,
                0.056,
                "Stability    /    Minimum posterior correlation eigenvalue over both runs. A positive value alone does not establish numerical robustness.",
            )
            pdf.savefig(fig)
            fig.savefig(output / f"{name}.png", dpi=120)


def compare(directories: Sequence[Path], output: Path) -> None:
    """Run every method serially on identical windows and export per-seed scores."""
    if not directories:
        raise ValueError("provide at least one coupled capture")
    cases = []
    seeds: set[int] = set()
    reference = _windows(directories[0])
    for index, directory in enumerate(directories):
        windows = reference if not index else _windows(directory)
        if windows[0].seed in seeds:
            raise ValueError("expected distinct seeds")
        seeds.add(windows[0].seed)
        for w, ref in zip(windows, reference, strict=True):
            if (
                w.profile != ref.profile
                or w.corrected != ref.corrected
                or any(
                    not np.array_equal(a, b)
                    for a, b in (
                        (w.time, ref.time),
                        (w.dt, ref.dt),
                        (w.outage, ref.outage),
                        (w.pv, ref.pv),
                        (w.attitude, ref.attitude),
                        (np.isfinite(w.star), np.isfinite(ref.star)),
                        (np.isfinite(w.gps), np.isfinite(ref.gps)),
                    )
                )
            ):
                raise ValueError(
                    "expected matched truth, schedule, profile and gain setting"
                )
            for dropout in (False, True):
                scores = [_run(w, m, dropout=dropout) for m in _METHODS]
                cases.append(
                    _Case(
                        seed=w.seed,
                        window=w.name,
                        start_s=float(w.time[0] - w.dt[0]),
                        end_s=float(w.time[-1]),
                        event_start_s=float(w.time[w.outage][0] - w.dt[w.outage][0]),
                        event_stop_s=float(w.time[w.outage][-1]),
                        gyro_dropout=dropout,
                        steps=len(w.dt),
                        scores=scores,
                    )
                )
    output.mkdir(parents=True, exist_ok=True)
    (output / "benchmark.json").write_text(
        dumps(
            {
                "profile": reference[0].profile,
                "correct_gain": reference[0].corrected,
                "cases": [asdict(c) for c in cases],
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    _report(cases, reference[0], output)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    compare(args.directories, args.output)
