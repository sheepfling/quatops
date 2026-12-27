"""Interacting multiple models for local-error Hamilton navigation estimates."""

from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, replace
from functools import partial
from math import isfinite
from typing import Self, get_args

import numpy as np
from numpy.typing import ArrayLike

from quatops.python import hamilton

from . import eskf, filtering
from ._filter import components, covariance, vector
from ._mixing import destination_probability, mix, reweight, transition_mass, validate
from ._sigma import root
from .angular import AngularModel
from .filtering import PVA, Algorithm, Frame, MotionAlgorithm
from .inference import Estimate, Rule, Update
from .measurements import GpsPosition, MeasurementModel, StarTracker, WorldVelocity
from .process_noise import ProcessNoise
from .switching import ModeWeight, TransitionModel, TransitionReport

__all__ = ["Bank", "GyroControl", "Mode", "ParameterEstimate"]


def _isotropic(std: float) -> np.ndarray:
    if not isfinite(std) or std <= 0:
        raise ValueError("expected a finite positive measurement std")
    return std**2 * np.eye(3)


@dataclass(frozen=True, slots=True, kw_only=True)
class GyroControl:
    """Held body rate in rad/s, sample std and bias walk strengths for one prediction."""

    gyro: hamilton.Vector
    gyro_std: float
    gyro_walk_std: float
    accel_walk_std: float

    def __post_init__(self) -> None:
        """Snapshot the rate and require finite nonnegative noise strengths."""
        object.__setattr__(self, "gyro", components(vector(self.gyro)))
        if any(
            not isfinite(v) or v < 0
            for v in (self.gyro_std, self.gyro_walk_std, self.accel_walk_std)
        ):
            raise ValueError("expected finite nonnegative noise strengths")


@dataclass(frozen=True, slots=True, kw_only=True)
class ParameterEstimate:
    """Scalar moments conditional on a shared state group and its probability."""

    mean: float
    variance: float
    probability: float


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Mode(ModeWeight):
    """One hypothesis and its transition entry rule.

    On a switch, enter receives the incoming 15-state navigation marginal
    and supplies the destination's additional states and prior. Omit it for
    unaugmented models. Self transitions retain the entire joint estimate.
    Set the same state_group on modes with identical state semantics to
    retain all coordinates and cross-covariances on switches within that
    group. Switches from outside the group still use enter.
    """

    model: eskf.TranslationModel | eskf.MotionModel
    state: eskf.State
    enter: Callable[[eskf.State], eskf.State] | None = None
    process_noise: ProcessNoise | None = None
    algorithm: MotionAlgorithm = "ekf"
    square_root: bool = False
    state_group: str | None = None

    def __post_init__(self) -> None:
        """Require an identified hypothesis with a valid probability."""
        ModeWeight.__post_init__(self)
        if self.state_group is not None and not self.state_group.strip():
            raise ValueError("expected a nonempty state group")
        if self.algorithm == "hybrid":
            if (
                not isinstance(self.model, eskf.MotionModel)
                or self.model.prediction_partition(self.state) is None
            ):
                raise TypeError("hybrid prediction requires a model partition")
        elif self.algorithm not in get_args(Algorithm.__value__):
            raise ValueError("unknown prediction algorithm")
        if (self.algorithm != "ekf" or self.square_root) and not isinstance(
            self.model, eskf.MotionModel
        ):
            raise ValueError("sigma-point and square-root modes require MotionModel")
        if self.enter is None and len(self.state.covariance) != 15:
            raise ValueError("augmented modes require an entry rule")


def _mix(states: Sequence[eskf.State], weights: np.ndarray) -> eskf.State:
    if len(states) == 1:
        return states[0]
    space = filtering.NavigationSpace()
    estimates: list[Estimate[eskf.Nominal]] = [
        Estimate(space=space, point=state, factor=root(state.covariance))
        for state in states
    ]
    estimate = mix(estimates, weights)
    return eskf.with_covariance(estimate.point, estimate.covariance)


def _same_layout(a: eskf.State, b: eskf.State) -> bool:
    return tuple(a.parameters) == tuple(b.parameters) and a.dimension == b.dimension


def _incoming(destination: Mode, source: Mode) -> eskf.State:
    if destination is source or (
        destination.state_group is not None
        and destination.state_group == source.state_group
    ):
        return source.state
    nav = source.state.without_parameters(drop_acceleration=True)
    state = nav if destination.enter is None else destination.enter(nav)
    if not _same_layout(destination.state, state):
        raise ValueError("entry rule changed destination state layout")
    return state


@dataclass(frozen=True, slots=True, kw_only=True, eq=False)
class Bank:
    """Ordered IMM hypotheses. All operations return new snapshots."""

    modes: tuple[Mode, ...]
    switching: TransitionModel[Mode] | None = None

    @property
    def dominant(self) -> Mode:
        """Return the most probable mode, breaking ties in bank order."""
        return max(self.modes, key=lambda mode: mode.probability)

    def __post_init__(self) -> None:
        """Require unique names and normalized probabilities."""
        modes = tuple(self.modes)
        validate(modes)
        groups: dict[str, eskf.State] = {}
        for mode in modes:
            if mode.state_group is not None:
                reference = groups.setdefault(mode.state_group, mode.state)
                if not _same_layout(reference, mode.state):
                    raise ValueError("incompatible state layouts in shared state group")
        object.__setattr__(self, "modes", modes)

    def estimate(self) -> eskf.State:
        """Fuse the 15 shared errors including between-mode uncertainty."""
        active = [m for m in self.modes if m.probability > 0]
        return _mix(
            [m.state.without_parameters(drop_acceleration=True) for m in active],
            np.array([m.probability for m in active]),
        )

    def parameter(self, name: str, *, state_group: str) -> ParameterEstimate:
        """Mix a named scalar within a group, including between-mode spread.

        Raises:
            ValueError: The group is inactive or has no such parameter.
        """
        active = [
            m for m in self.modes if m.state_group == state_group and m.probability > 0
        ]
        if not active or name not in active[0].state.parameters:
            raise ValueError("expected an active state group containing the parameter")
        state = active[0].state
        axis = (
            state.dimension
            - len(state.parameters)
            + tuple(state.parameters).index(name)
        )
        total = sum(m.probability for m in active)
        mean = sum((m.probability / total) * m.state.parameters[name] for m in active)
        variance = sum(
            (m.probability / total)
            * (m.state.covariance[axis, axis] + (m.state.parameters[name] - mean) ** 2)
            for m in active
        )
        return ParameterEstimate(mean=mean, variance=float(variance), probability=total)

    def project(self, *, frame: Frame) -> PVA:
        """Project each active model before combining PVA moments in common axes."""
        projections: list[PVA] = []
        weights: list[float] = []
        for m in self.modes:
            if not m.probability:
                continue
            if not isinstance(m.model, eskf.MotionModel):
                raise TypeError(
                    "projection requires a MotionModel for each active mode"
                )
            projections.append(
                filtering.project(
                    m.state, model=m.model, frame=frame, algorithm=m.algorithm
                )
            )
            weights.append(m.probability)
        values = np.array(
            [
                np.concatenate([v.position, v.velocity, v.acceleration])
                for v in projections
            ]
        )
        mean = np.asarray(weights) @ values
        p = np.zeros((9, 9))
        for v, x, w in zip(projections, values, weights, strict=True):
            p += w * (v.covariance + np.outer(x - mean, x - mean))
        return PVA(
            frame=frame,
            position=components(mean[:3]),
            velocity=components(mean[3:6]),
            acceleration=components(mean[6:]),
            covariance=covariance(p, 9),
        )

    def advance(
        self,
        control: GyroControl,
        *,
        dt: float,
        start: float | None = None,
        transition: ArrayLike | None = None,
        on_transition: Callable[[TransitionReport], None] | None = None,
        model_for: Callable[[Mode], eskf.MotionModel | eskf.TranslationModel]
        | None = None,
    ) -> Self:
        """Predict with a bundled gyro control and the configured switching law."""
        return self.predict(
            gyro=control.gyro,
            gyro_std=control.gyro_std,
            gyro_walk_std=control.gyro_walk_std,
            accel_walk_std=control.accel_walk_std,
            dt=dt,
            start=start,
            transition=transition,
            on_transition=on_transition,
            model_for=model_for,
        )

    def predict(
        self,
        *,
        transition: ArrayLike | None = None,
        start: float | None = None,
        on_transition: Callable[[TransitionReport], None] | None = None,
        model_for: Callable[[Mode], eskf.MotionModel | eskf.TranslationModel]
        | None = None,
        gyro: ArrayLike,
        dt: float,
        gyro_std: float,
        gyro_walk_std: float,
        accel_walk_std: float,
    ) -> Self:
        """Mix and predict once. Each transition row gives P(destination | source).

        An explicit matrix overrides switching for this interval. Supply start
        in seconds for schedules and on_transition for a mass snapshot. Use identity
        without switching. Gyro and bias noise units follow eskf.predict_motion.

        Optional model_for binds interval controls once per active destination
        after mixing. It receives the incoming state, including any newly
        initialized parameters. The returned bank retains the selected models.
        """
        modes: list[Mode] = []
        for destination in self._mixed(transition, start, on_transition, dt):
            if not destination.probability:
                modes.append(destination)
                continue
            if model_for is not None:
                model = model_for(destination)
                if model is not destination.model:
                    destination = replace(destination, model=model)
            mixed = destination.state
            if isinstance(destination.model, eskf.MotionModel):
                propagate = partial(
                    filtering.predict,
                    model=destination.model,
                    algorithm=destination.algorithm,
                    process_noise=destination.process_noise,
                    gyro=gyro,
                    dt=dt,
                    gyro_std=gyro_std,
                    gyro_walk_std=gyro_walk_std,
                    accel_walk_std=accel_walk_std,
                )
                predicted = (
                    propagate(filtering.RootState.from_state(mixed)).full()
                    if destination.square_root
                    else propagate(mixed)
                )
            else:
                predicted = eskf.predict_motion(
                    mixed,
                    model=destination.model,
                    process_noise=destination.process_noise,
                    gyro=gyro,
                    dt=dt,
                    gyro_std=gyro_std,
                    gyro_walk_std=gyro_walk_std,
                    accel_walk_std=accel_walk_std,
                )
            modes.append(replace(destination, state=predicted))
        return replace(self, modes=tuple(modes))

    def _mixed(
        self,
        transition: ArrayLike | None,
        start: float | None,
        on_transition: Callable[[TransitionReport], None] | None,
        dt: float,
    ) -> Iterator[Mode]:
        mass = transition_mass(
            self.modes,
            transition,
            self.switching,
            dt=dt,
            start=start,
            on_transition=on_transition,
        )
        for destination, column in zip(self.modes, mass.T, strict=True):
            total = float(column.sum())
            if not total:
                yield replace(destination, probability=0.0)
                continue
            states = [
                _incoming(destination, source)
                for source, w in zip(self.modes, column, strict=True)
                if w > 0
            ]
            mixed = _mix(states, column[column > 0] / total)
            yield replace(
                destination, state=mixed, probability=destination_probability(total)
            )

    def predict_angular(
        self,
        *,
        rotation: Callable[[Mode], AngularModel],
        dt: float,
        gyro_walk_std: float,
        accel_walk_std: float,
        transition: ArrayLike | None = None,
        start: float | None = None,
        on_transition: Callable[[TransitionReport], None] | None = None,
    ) -> Self:
        """Mix and advance latent-rate EKF modes without a gyro control.

        Select a rotation law for each active mixed mode. Initialize angular
        parameters in each entry rule or share a compatible state group.
        Use update with BodyRate for each independent gyro sample.
        """
        modes: list[Mode] = []
        for mode in self._mixed(transition, start, on_transition, dt):
            if not mode.probability:
                modes.append(mode)
                continue
            if (
                mode.algorithm != "ekf"
                or mode.square_root
                or not isinstance(mode.model, eskf.MotionModel)
            ):
                raise ValueError(
                    "angular prediction requires full covariance EKF motion models"
                )
            predicted = rotation(mode).predict(
                mode.state,
                model=mode.model,
                dt=dt,
                gyro_walk_std=gyro_walk_std,
                accel_walk_std=accel_walk_std,
                process_noise=mode.process_noise,
            )
            modes.append(replace(mode, state=predicted))
        return replace(self, modes=tuple(modes))

    def predict_increment(
        self,
        *,
        rotation: Callable[[Mode], AngularModel],
        dt: float,
        delta_angle: hamilton.Vector,
        gyro_noise: np.ndarray,
        accel_walk_std: float = 0.0,
        transition: ArrayLike | None = None,
        start: float | None = None,
        on_transition: Callable[[TransitionReport], None] | None = None,
        on_mode: Callable[[Update[Mode]], None] | None = None,
    ) -> Self:
        """Mix latent-rate modes and condition once on a body gyro increment.

        Supply radians and the joint 6×6 angle and gyro bias increment covariance
        used by AngularModel.predict_increment. Each predictive likelihood updates
        the mode weights. The optional callback receives per-mode innovations
        before normalization. Use predict_angular alone when the sample is absent.
        """

        def condition(mode: Mode) -> Update[Mode]:
            if (
                mode.algorithm != "ekf"
                or mode.square_root
                or not isinstance(mode.model, eskf.MotionModel)
            ):
                raise ValueError(
                    "angular prediction requires full covariance EKF motion models"
                )
            update = rotation(mode).increment_diagnostics(
                mode.state,
                model=mode.model,
                dt=dt,
                delta_angle=delta_angle,
                gyro_noise=gyro_noise,
                accel_walk_std=accel_walk_std,
                process_noise=mode.process_noise,
            )
            return update.with_state(replace(mode, state=update.state.state))

        mixed = tuple(self._mixed(transition, start, on_transition, dt))
        modes = reweight(mixed, condition, on_mode)
        if modes is None:
            raise ArithmeticError("no finite gyro increment likelihood")
        return replace(self, modes=modes)

    def observe_velocity(self, measured: ArrayLike, *, std: float) -> Self:
        """Update probabilities and estimates from world velocity in m/s."""
        return self.update(
            WorldVelocity(
                velocity=components(vector(measured)), covariance=_isotropic(std)
            )
        )

    def observe_position(self, measured: ArrayLike, *, std: float) -> Self:
        """Update probabilities and estimates from world position in meters."""
        return self.update(
            GpsPosition(
                position=components(vector(measured)), covariance=_isotropic(std)
            )
        )

    def observe_attitude(self, measured: hamilton.Quaternion, *, std: float) -> Self:
        """Fuse body-to-world attitude with isotropic angular std in radians."""
        return self.update(StarTracker(attitude=measured, covariance=_isotropic(std)))

    def update(
        self,
        measurement: MeasurementModel | Callable[[Mode], MeasurementModel],
        *,
        algorithm: Rule = "ekf",
        max_nis: float | None = None,
        on_mode: Callable[[Update[Mode]], None] | None = None,
    ) -> Self:
        """Condition active hypotheses on the same independent observation.

        Pass a model or a factory called once per active mode. Factories must
        describe the same observation in comparable residual coordinates.
        Choose the measurement rule independently of prediction. A per-mode
        gate assigns zero weight to rejected hypotheses. If all reject,
        discard the observation and retain this bank unchanged.
        Optional on_mode receives each active mode's Update in bank order
        before reweighting, including rejections.
        """

        def condition(mode: Mode) -> Update[Mode]:
            result = filtering.update(
                mode.state,
                measurement
                if isinstance(measurement, MeasurementModel)
                else measurement(mode),
                algorithm=algorithm,
                max_nis=max_nis,
            )
            return result.with_state(
                replace(mode, state=result.state) if result.accepted else mode
            )

        modes = reweight(self.modes, condition, on_mode)
        return self if modes is None else replace(self, modes=modes)
