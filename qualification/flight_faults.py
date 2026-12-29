"""Matched IMU faults, extended outages and recovery from saved flight checkpoints."""

from argparse import ArgumentParser
from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from json import dumps
from pathlib import Path

import numpy as np

from qualification.flight_benchmark import _METHODS, _run, _Window, _windows
from qualification.rotation_flight import Predictor
from quatops.numpy.hamilton.wxyz import boxminus
from quatops.python import hamilton
from quatops_estimation import eskf

__all__ = ["run"]


class _Fault(StrEnum):
    GYRO = "gyro"
    GPS = "gps"
    STARS = "tracker"
    BOTH = "unaided"
    ACCEL_CLIP = "accel_clip"
    GYRO_CLIP = "gyro_clip"
    BIAS = "bias_step"
    DRIFT = "bias_ramp"
    SPIKE = "gps_spike"
    FALSE_FIX = "tracker_outlier"
    TIME = "clock_jitter"
    DROPPED = "lost_imu"
    DUPLICATE = "duplicate_gps"
    DELAY = "late_gps"


def _inject(w: _Window, fault: _Fault, duration: float) -> _Window:
    start = w.time[w.outage][0]
    mask = (w.time >= start) & (w.time < start + duration)
    gps = w.gps.copy()
    star = w.star.copy()
    gyro = w.gyro.copy()
    force = w.force.copy()
    dt = w.dt.copy()
    if fault in (_Fault.GPS, _Fault.BOTH):
        gps[mask] = np.nan
    if fault in (_Fault.STARS, _Fault.BOTH):
        star[mask] = np.nan
    if fault == _Fault.GYRO:
        gyro[mask] = np.nan
    elif fault == _Fault.ACCEL_CLIP:
        force[mask] = np.clip(force[mask], -5.0, 5.0)
    elif fault == _Fault.GYRO_CLIP:
        gyro[mask] = np.clip(gyro[mask], -0.01, 0.01)
    elif fault in (_Fault.BIAS, _Fault.DRIFT):
        gain = (
            np.ones(mask.sum())
            if fault == _Fault.BIAS
            else np.linspace(0, 1, mask.sum())
        )
        gyro[mask, 0] += np.deg2rad(0.5) * gain
    elif fault == _Fault.SPIKE:
        gps[np.flatnonzero(mask & np.isfinite(gps[:, 0]))[0], 0] += 100
    elif fault == _Fault.FALSE_FIX:
        k = np.flatnonzero(mask & np.isfinite(star[:, 0]))[0]
        star[k] = hamilton.boxplus(tuple(star[k]), (0.0, 0.0, 0.2), frame="body")
    elif fault == _Fault.TIME:
        # Perturb timestamp differences, retaining the original acquisition order.
        jitter = np.where(mask, 0.002 * (-1.0) ** np.arange(len(dt)), 0.0)
        dt += np.diff(jitter, prepend=0.0)
    elif fault == _Fault.DROPPED:
        first = int(np.flatnonzero(mask)[0])
        force[mask] = force[first - 1]
        gyro[mask] = gyro[first - 1]
    elif fault == _Fault.DUPLICATE:
        k = np.flatnonzero(mask & np.isfinite(gps[:, 0]))
        gps[k + 1] = gps[k]
    elif fault == _Fault.DELAY:
        # Naive receiver applies stale GPS at arrival. This is a negative control.
        k = np.flatnonzero(mask & np.isfinite(gps[:, 0]))
        gps[k[1:]] = gps[k[:-1]]
        gps[k[0]] = np.nan
    return replace(w, dt=dt, gps=gps, star=star, gyro=gyro, force=force, outage=mask)


@dataclass(frozen=True, slots=True, kw_only=True)
class _Result:
    fault: str
    duration_s: float
    method: str
    clean_peak_deg: float
    clean_peak_m: float
    peak_deg: float
    peak_m: float
    recovery_s: float | None
    error_at_end_deg: float
    error_at_end_m: float


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class _Errors:
    angle: np.ndarray
    position: np.ndarray


def _errors(w: _Window, history: list[eskf.State]) -> _Errors:
    angle = np.linalg.norm(
        np.rad2deg(
            boxminus(w.attitude, np.array([s.attitude for s in history]), frame="body")
        ),
        axis=1,
    )
    position = np.linalg.norm(
        w.pv[:, :3] - np.array([s.position for s in history]), axis=1
    )
    return _Errors(angle=angle, position=position)


def _score(w: _Window, fault: _Fault, duration: float, method: Predictor) -> _Result:
    clean: list[eskf.State] = []
    history: list[eskf.State] = []
    config = next(m for m in _METHODS if m.rotation == method)
    _run(w, config, dropout=False, on_step=clean.append)
    w = _inject(w, fault, duration)
    _run(w, config, dropout=fault == _Fault.GYRO, on_step=history.append)
    dirty = _errors(w, history)
    baseline = _errors(w, clean)
    angle = dirty.angle
    position = dirty.position
    end = int(np.flatnonzero(w.outage)[-1])
    # Two continuous seconds inside both limits, counted from restoration.
    good = (angle < 1) & (position < 10)
    k = np.flatnonzero(
        np.convolve(good[end + 1 :].astype(int), np.ones(20), mode="valid") == 20
    )
    return _Result(
        fault=fault.value,
        duration_s=duration,
        method=method.value,
        clean_peak_deg=float(baseline.angle[w.outage].max()),
        clean_peak_m=float(baseline.position[w.outage].max()),
        peak_deg=float(angle[w.outage].max()),
        peak_m=float(position[w.outage].max()),
        error_at_end_deg=float(angle[end]),
        error_at_end_m=float(position[end]),
        recovery_s=float(w.time[end + 1 + k[0]] - w.time[end]) if len(k) else None,
    )


def run(directory: Path, output: Path) -> None:
    """Run outages around entry and faults near first acquisition on 10 Hz data."""
    with np.load(directory / "sensors.npz", allow_pickle=False) as data:
        if int(data["hz"]) != 10:
            raise ValueError("fault timing requires 10 Hz")
    acquisition, entry, deployment = _windows(directory, tail_s=95.0)
    # Only entry has enough remaining history for the longest outage.
    long = _windows(directory, tail_s=335.0, only="entry")[0]
    results = []
    lengths: tuple[int, ...]
    for fault in _Fault:
        if fault == _Fault.GYRO:
            lengths = (1, 5, 15, 30, 60)
        elif fault in (_Fault.GPS, _Fault.STARS, _Fault.BOTH):
            lengths = (10, 60, 300)
        else:
            lengths = (5,)
        for duration in lengths:
            base = (
                long
                if duration > 60
                else entry
                if fault in (_Fault.GYRO, _Fault.GPS, _Fault.STARS, _Fault.BOTH)
                else acquisition
            )
            if fault == _Fault.GYRO_CLIP:
                base = deployment
            start = base.time[base.outage][0]
            stop = int(np.searchsorted(base.time, start + duration + 30, side="right"))
            w = _prefix(base, stop)
            for method in Predictor if fault == _Fault.GYRO else (Predictor.GYRO,):
                results.append(_score(w, fault, duration, method))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        dumps(
            {
                "profile": entry.profile,
                "seed": entry.seed,
                "correct_gain": entry.corrected,
                "results": [asdict(r) for r in results],
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


def _prefix(w: _Window, stop: int) -> _Window:
    return replace(
        w,
        time=w.time[:stop],
        dt=w.dt[:stop],
        gyro=w.gyro[:stop],
        force=w.force[:stop],
        gps=w.gps[:stop],
        star=w.star[:stop],
        attitude=w.attitude[:stop],
        pv=w.pv[:stop],
        outage=w.outage[:stop],
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.directory, args.output)
