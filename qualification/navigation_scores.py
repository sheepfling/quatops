"""Joint navigation scores from the IMM's common 15-state posterior."""

from argparse import ArgumentParser
from dataclasses import asdict, dataclass
from json import dumps
from math import degrees, sqrt
from pathlib import Path

import numpy as np
from scipy.stats import chi2

from qualification.friendship import Phase
from quatops.numpy.hamilton.wxyz import boxminus, from_xyzw, to_rotvec

__all__ = ["NavigationReport", "NavigationScore", "evaluate"]


@dataclass(frozen=True, slots=True, kw_only=True)
class NavigationScore:
    """Time-weighted vector RMS and consistency, with NIS per available fix."""

    seconds: float
    blocks: int
    shortest_block_s: float
    longest_block_s: float
    position_m: float
    velocity_m_s: float
    attitude_deg: float
    predicted_attitude_rms_deg: float
    mean_attitude_covariance_deg2: list[list[float]]
    interval_rate_rms_deg_s: float | None
    peak_attitude_deg: float
    accel_bias_m_s2: float
    gyro_bias_rad_s: float
    imu_acceleration_m_s2: float
    predicted_acceleration_m_s2: float
    pv_nees: float
    attitude_nees: float
    joint_nees: float
    peak_joint_nees: float
    joint_coverage95: float
    attitude_coverage95: float
    fixes: int
    stars: int
    pv_nis: float | None
    star_nis: float | None


@dataclass(frozen=True, slots=True, kw_only=True)
class NavigationReport:
    """Flight, phase and fixed entry-window diagnostics for a single trace."""

    flight: NavigationScore
    phases: dict[Phase, NavigationScore]
    entry_window: NavigationScore | None
    before_first_star: NavigationScore | None
    after_first_star: NavigationScore | None


def evaluate(path: Path) -> NavigationReport:
    """Score a complete trace, including entry blocks with endpoints in [600,900) s."""
    with np.load(path, allow_pickle=False) as data:
        seconds = data["seconds"]
        dt = np.diff(seconds, prepend=0.0)
        phase = data["phase"]
        if set(phase) != set(Phase):
            raise ValueError("expected all flight phases")
        for key in ("prior", "posterior"):
            mass = data[key]
            if np.any(mass < 0) or not np.allclose(
                mass.sum(axis=1), 1.0, rtol=0.0, atol=1e-9
            ):
                raise ValueError(f"invalid {key} probabilities")
        covariance = data["covariance"]
        if (
            covariance.shape != (len(dt), 15, 15)
            or not np.isfinite(covariance).all()
            or not np.allclose(covariance, covariance.transpose(0, 2, 1))
        ):
            raise ValueError("expected symmetric finite navigation covariance")
        np.linalg.cholesky(covariance)
        error = data["error"]
        pv = data["pv_nees"]
        attitude = data["attitude_nees"]
        joint = data["joint_nees"]
        fix = data["pv_white"]
        star = data["star_white"]
        truth = data["acceleration"]
        imu = data["imu_acceleration"] - truth
        model = data["model_acceleration"] - truth
        if (
            not len(dt)
            or np.any(dt <= 0)
            or not all(
                np.isfinite(a).all()
                for a in (dt, error, pv, attitude, joint, imu, model)
            )
        ):
            raise ValueError(
                "expected increasing times and finite navigation diagnostics"
            )
        rate_error = None
        if "delta_rotation_wxyz" in data:
            truth_q = from_xyzw(data["attitude_xyzw"])
            initial = np.vstack(([1.0, 0.0, 0.0, 0.0], truth_q[:-1]))
            true_delta = boxminus(truth_q, initial, frame="body")
            rate_error = (true_delta - to_rotvec(data["delta_rotation_wxyz"])) / dt[
                :, None
            ]
        angle = np.linalg.norm(error[:, 6:9], axis=1)

        def segment(rows: np.ndarray) -> NavigationScore:
            weights = dt[rows]

            def mean(values: np.ndarray) -> float:
                return float(np.average(values[rows], weights=weights))

            def rms(values: np.ndarray) -> float:
                return sqrt(mean(np.sum(values**2, axis=1)))

            def observations(values: np.ndarray) -> np.ndarray:
                selected = values[rows]
                visible = selected[~np.isnan(selected).all(axis=1)]
                if not np.isfinite(visible).all():
                    raise ValueError("incomplete whitened observation")
                return np.sum(visible**2, axis=1)

            fixes, stars = observations(fix), observations(star)
            attitude_p = (
                np.average(covariance[rows, 6:9, 6:9], axis=0, weights=weights)
                * (180 / np.pi) ** 2
            )
            return NavigationScore(
                predicted_attitude_rms_deg=sqrt(float(np.trace(attitude_p))),
                mean_attitude_covariance_deg2=attitude_p.tolist(),
                interval_rate_rms_deg_s=degrees(rms(rate_error))
                if rate_error is not None
                else None,
                seconds=float(weights.sum()),
                blocks=len(weights),
                shortest_block_s=float(weights.min()),
                longest_block_s=float(weights.max()),
                position_m=rms(error[:, :3]),
                velocity_m_s=rms(error[:, 3:6]),
                attitude_deg=degrees(sqrt(mean(angle**2))),
                peak_attitude_deg=degrees(float(angle[rows].max())),
                accel_bias_m_s2=rms(error[:, 9:12]),
                gyro_bias_rad_s=rms(error[:, 12:15]),
                imu_acceleration_m_s2=rms(imu),
                predicted_acceleration_m_s2=rms(model),
                pv_nees=mean(pv),
                attitude_nees=mean(attitude),
                joint_nees=mean(joint),
                peak_joint_nees=float(joint[rows].max()),
                joint_coverage95=mean(joint <= chi2.ppf(0.95, 15)),
                attitude_coverage95=mean(attitude <= chi2.ppf(0.95, 3)),
                fixes=len(fixes),
                stars=len(stars),
                pv_nis=float(fixes.mean()) if len(fixes) else None,
                star_nis=float(stars.mean()) if len(stars) else None,
            )

        entry = phase == Phase.ENTRY
        age = (
            data["phase_seconds"]
            if "phase_seconds" in data
            else np.round(np.cumsum(dt * entry), 8)
        )
        window = entry & (age >= 600) & (age < 900)
        visible = np.flatnonzero(np.isfinite(star[:, 0]))
        before = after = None
        if visible.size:
            first = seconds[visible[0]]
            pre = (seconds >= first - 60) & (seconds < first)
            if pre.any():
                before = segment(pre)
            after = segment((seconds >= first) & (seconds < first + 60))
        return NavigationReport(
            before_first_star=before,
            after_first_star=after,
            flight=segment(np.ones(len(dt), dtype=bool)),
            phases={p: segment(phase == p) for p in Phase if np.any(phase == p)},
            entry_window=segment(window) if window.any() else None,
        )


def _main() -> None:
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path, nargs="+")
    args = parser.parse_args()
    for trace in args.traces:
        print(dumps({"trace": str(trace), **asdict(evaluate(trace))}, allow_nan=False))


if __name__ == "__main__":
    _main()
