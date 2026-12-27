"""Local sensitivity and conditioning checks on a coupled navigation capture."""

from argparse import ArgumentParser
from dataclasses import asdict, dataclass, replace
from json import dumps
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from qualification import friendship_imu as replay
from qualification.flight_benchmark import _METHODS, _run, _Window, _windows
from quatops_estimation import eskf, filtering

__all__ = ["run"]


def _spectrum(w: _Window) -> dict[str, list[float]]:
    """Return singular values by sensor subset for initial errors in prior sigma units."""
    point: eskf.Nominal = w.prior
    phi = np.linalg.cholesky(w.prior.covariance)
    gps: list[np.ndarray] = []
    stars: list[np.ndarray] = []
    for i, dt in enumerate(w.dt):
        mid = np.asarray(point.position) + 0.5 * dt * np.asarray(point.velocity)
        model = eskf.SpecificForce(
            accel=tuple(w.force[i]), gravity=tuple(replay._gravity(mid)), accel_std=0.0
        )
        step = eskf.motion_dynamics(
            point,
            translation=model(point, dt),
            gyro=w.gyro[i],
            dt=dt,
            gyro_std=0.0,
            gyro_walk_std=0.0,
            accel_walk_std=0.0,
        )
        assert step.transition is not None
        phi = step.transition @ phi
        point = step.point
        if np.isfinite(w.gps[i, 0]):
            gps.extend((phi[:3] / 3, phi[3:6] / 0.15))
        if np.isfinite(w.star[i, 0]):
            stars.append(phi[6:9] / replay._Aiding.star_std)
    return {
        name: np.linalg.svd(
            np.vstack([*rows, np.zeros_like(phi)]), compute_uv=False
        ).tolist()
        for name, rows in (("GPS", gps), ("tracker", stars), ("both", gps + stars))
    }


@dataclass(frozen=True, slots=True, kw_only=True)
class _Stability:
    case: str
    method: str
    min_eigenvalue: float
    max_asymmetry: float
    angle_deg: float
    elapsed_us: float


def _stability(w: _Window) -> list[_Stability]:
    results = []
    for case in ("thin", "correlated", "tiny step", "large reset"):
        p = w.prior.covariance.copy()
        if case == "thin":
            p[2] *= 1e-6
            p[:, 2] *= 1e-6
        if case == "correlated":
            p = np.diag(p.diagonal())
            p[6, 12] = p[12, 6] = 0.999999999 * np.sqrt(p[6, 6] * p[12, 12])
        prior = replace(w.prior, covariance=p)
        if case == "large reset":
            delta = np.zeros(15)
            delta[6] = np.deg2rad(60)
            p[6:9, 6:9] += np.eye(3) * 0.5
            prior = eskf.with_covariance(prior.plus(delta), p)
        dt = w.dt.copy()
        if case == "tiny step":
            # Synthetic numerical probe only. Freeze the sensor schedule by index.
            dt[:] = 1e-5
        for method in _METHODS:
            if method.name in ("imm", "independent") or method.rotation.value != "gyro":
                continue
            score = _run(replace(w, prior=prior, dt=dt), method, dropout=False)
            results.append(
                _Stability(
                    case=case,
                    method=method.name,
                    min_eigenvalue=score.min_correlation_eigenvalue,
                    max_asymmetry=score.max_symmetry_error,
                    angle_deg=score.attitude_deg,
                    elapsed_us=score.median_us,
                )
            )
    return results


def _precise[T: (eskf.State, filtering.RootState)](state: T) -> float:
    for _ in range(250):
        state = filtering.observe_position(state, (0.0, 0.0, 0.0), std=1e-5)
    full = state.full() if isinstance(state, filtering.RootState) else state
    np.linalg.cholesky(full.covariance)
    return float(full.covariance[0, 0])


def run(directory: Path, output: Path) -> None:
    """Check all three events and stress covariance arithmetic at acquisition."""
    windows = _windows(directory)
    spectra = {w.name: _spectrum(w) for w in windows}
    stability = _stability(windows[0])
    state = replace(windows[0].prior, position=(0.0, 0.0, 0.0), covariance=np.eye(15))
    precise = {
        "full": _precise(state),
        "root": _precise(filtering.RootState.from_state(state)),
        "reference": 1 / (1 + 250 / 1e-10),
    }
    output.mkdir(parents=True, exist_ok=True)
    (output / "stability.json").write_text(
        dumps(
            {
                "profile": windows[0].profile,
                "seed": windows[0].seed,
                "spectra": spectra,
                "stress": [asdict(r) for r in stability],
                "repeated_position_variance": precise,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    fig = Figure(figsize=(12, 5), layout="constrained")
    for ax, (name, sensors) in zip(
        fig.subplots(1, 3, sharey=True), spectra.items(), strict=True
    ):
        for label, spectrum in sensors.items():
            ax.semilogy(range(1, 16), np.maximum(spectrum, 1e-12), ".-", label=label)
        ax.axhline(1, color="grey", ls="--")
        ax.set(xlabel="Singular value index", title=name.title())
        ax.legend()
    fig.axes[0].set_ylabel("Whitened sensitivity (floor 1e−12)")
    fig.suptitle(
        f"Local observability   /   {windows[0].profile}   /   seed {windows[0].seed}"
    )
    fig.savefig(output / "observability.png", dpi=140)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.directory, args.output)
