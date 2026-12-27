"""Paired prelaunch alignment and GPS sensitivity through first tracker acquisition."""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from json import dumps
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from matplotlib.figure import Figure
from scipy.stats import chi2

from qualification import _imu_study as imu
from qualification.friendship_imu import Mission, _initial_state
from qualification.rotation_flight import Predictor, _fly, _Trial, capture
from quatops.numpy.hamilton.wxyz import boxminus
from quatops_estimation import eskf
from quatops_estimation.ensemble import summary

__all__ = ["run"]


def _aligned(base: eskf.State, seed: int) -> eskf.State:
    # Independent stationary gravity and surveyed field readings before launch.
    rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(4,)))
    ref = imu.References(
        force=imu.UP + rng.normal(0, imu.STATIC_ACCEL_STD, 3),
        field=imu.FIELD + rng.normal(0, imu.FIELD_STD, 3),
    )
    info = np.zeros((3, 3))
    for vector, std in ((imu.UP, imu.STATIC_ACCEL_STD), (imu.FIELD, imu.FIELD_STD)):
        info += (vector @ vector * np.eye(3) - np.outer(vector, vector)) / std**2
    p = base.covariance.copy()
    p[6:9, 6:9] = np.linalg.solve(info, np.eye(3))
    return replace(base, attitude=ref.align(), covariance=p)


@dataclass(frozen=True, slots=True, kw_only=True)
class _TrialScore:
    seed: int
    case: str
    first_fix_s: float
    before_deg: float
    after_deg: float
    minute_nees: float
    prior_nees: float
    posterior_nees: float
    nis: float
    position_m: float


def _launch(mission: Mission) -> list[_TrialScore]:
    with TemporaryDirectory() as tmp:
        source = Path(tmp) / "sensors.npz"
        capture(source, mission, coupled=True, until_s=230.0)
        with np.load(source, allow_pickle=False) as data:
            time = data["seconds"]
            truth = data["truth_wxyz"]
            position = data["truth_pv"][:, :3]
            first = int(np.flatnonzero(np.isfinite(data["star_wxyz"][:, 0]))[0])
        base = _initial_state(mission.seed)
        rows = []
        for name, initial in (
            ("standard", base),
            ("aligned", _aligned(base, mission.seed)),
            ("no GPS", base),
        ):
            path = Path(tmp) / name
            path.mkdir()
            _fly(
                _Trial(
                    directory=path,
                    predictor=Predictor.GYRO,
                    acceleration_density=1e-5,
                    jerk_density=1e-4,
                    correct_gain=True,
                ),
                initial=initial,
                source=source,
                use_gps=name != "no GPS",
            )
            with np.load(path / "gyro.npz", allow_pickle=False) as out:
                err = boxminus(truth, out["attitude_wxyz"], frame="body")
                cov = out["angle_covariance"]
                angle = np.linalg.norm(np.rad2deg(err), axis=1)
                t = time - time[first]
                mask = (t >= -60) & (t < 0)
                white = np.linalg.solve(
                    np.linalg.cholesky(cov[mask]), err[mask, :, None]
                )
                rows.append(
                    _TrialScore(
                        seed=mission.seed,
                        case=name,
                        first_fix_s=float(time[first]),
                        before_deg=float(
                            np.sqrt(np.mean(angle[(t >= -60) & (t < 0)] ** 2))
                        ),
                        after_deg=float(
                            np.sqrt(np.mean(angle[(t >= 0) & (t < 60)] ** 2))
                        ),
                        minute_nees=float(np.mean(np.sum(white**2, axis=1))),
                        prior_nees=imu.score(err[first - 1], cov[first - 1]),
                        posterior_nees=imu.score(err[first], cov[first]),
                        nis=float(out["star_nis"][first]),
                        position_m=float(
                            np.linalg.norm(
                                out["pv"][first - 1, :3] - position[first - 1]
                            )
                        ),
                    )
                )
        return rows


def run(
    output: Path,
    *,
    profile: str = "ICM-42688-P",
    seed: int = 81889,
    trials: int = 32,
    workers: int = 1,
) -> None:
    """Compare paired 10 Hz launches. Use one independent score per trial per epoch."""
    if trials < 1:
        raise ValueError("expected positive trial count")
    missions = [
        Mission(profile=profile, seed=seed + i, powered=True, lifting=True)
        for i in range(trials)
    ]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [row for group in pool.map(_launch, missions) for row in group]
    output.mkdir(parents=True, exist_ok=True)
    report = {}
    fig = Figure(figsize=(11, 6), layout="constrained")
    axes = fig.subplots(1, 2)
    for name in dict.fromkeys(row.case for row in rows):
        subset = [r for r in rows if r.case == name]
        prior = [r.prior_nees for r in subset]
        after = [r.posterior_nees for r in subset]
        before = [r.before_deg for r in subset]
        report[name] = {
            "minute_nees": float(np.mean([r.minute_nees for r in subset])),
            "before_nees": asdict(summary(prior, 3)),
            "after_nees": asdict(summary(after, 3)),
            "first_nis": asdict(summary([r.nis for r in subset], 3)),
            "prior_coverage95": float(np.mean(np.asarray(prior) <= chi2.ppf(0.95, 3))),
            "before_rms_deg": float(np.sqrt(np.mean(np.square(before)))),
            "after_rms_deg": float(np.sqrt(np.mean([r.after_deg**2 for r in subset]))),
            "before_percentiles_deg": np.percentile(before, [50, 95, 99]).tolist(),
            "worst_seed": subset[int(np.argmax(before))].seed,
        }
        for ax, values in zip(axes, (prior, after), strict=True):
            ax.plot(
                np.sort(values), np.arange(1, trials + 1) / trials, label=name, lw=2
            )
    for ax, label in zip(
        axes, ("Last sample before acquisition", "First corrected sample"), strict=True
    ):
        x = np.geomspace(0.001, 100, 250)
        ax.plot(x, chi2.cdf(x, 3), "k--", label="χ² (3)")
        ax.set(
            xscale="log",
            title=label,
            xlabel="Attitude NEES",
            ylabel="Cumulative fraction of launches",
        )
        ax.grid(alpha=0.2)
        ax.legend()
    fig.suptitle(f"{profile}   /   {trials} paired launches   /   80 km tracker gate")
    fig.savefig(output / "alignment.png", dpi=140)
    (output / "alignment.json").write_text(
        dumps(
            {
                "profile": profile,
                "summary": report,
                "trials": [asdict(r) for r in rows],
            },
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile", default="ICM-42688-P")
    parser.add_argument("--trials", type=int, default=32)
    parser.add_argument("--seed", type=int, default=81889)
    parser.add_argument("--workers", type=int, default=1)
    run(**vars(parser.parse_args()))
