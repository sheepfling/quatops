"""Model and observation contracts for competing parachute dynamics."""

from dataclasses import replace

import numpy as np
import pytest

from qualification import _canopy, friendship
from qualification import _flight_dynamics as dynamics
from qualification import friendship_bank as study
from qualification.friendship import Phase
from qualification.friendship_imu import Mission
from quatops_estimation import eskf
from quatops_estimation.filtering import MotionAlgorithm
from quatops_estimation.imm import Bank


def _point(swing: bool) -> eskf.State:
    nav = study._initial(Mission(), "ekf", False).estimate()
    up = np.array([0.8, 0.48, 0.36])
    p = up * (friendship._R + 2200)
    v = np.cross([0.0, 0.0, friendship._SPIN], p) - 15 * up + [2.0, -1.0, 0.0]
    state = _canopy.CanopyDynamics.enter(
        replace(nav, position=tuple(p), velocity=tuple(v)), swing=swing
    )
    values = [friendship.CANOPY_DRAG, 3.0, -0.5, 0.3, -0.1]
    if swing:
        values.extend([0.1, -0.4, 0.3, 0.2])
    return replace(state, parameters=dict(zip(state.parameters, values, strict=True)))


@pytest.mark.parametrize("swing", [False, True])
def test_canopy_linearizations(swing: bool) -> None:
    state = _point(swing)
    model = _canopy.CanopyDynamics(
        forces=[friendship._GRAVITY, _canopy.LOAD], substeps=4
    )
    dt = 0.4
    step = model(state, dt)
    reading = study._AirReading(
        reading=np.zeros(3), covariance=np.eye(3), midpoint_s=dt / 2
    )
    h = reading.jacobian(state)
    for i in range(state.dimension):
        eps = 0.1 if i < 3 else 1e-5
        delta = np.eye(state.dimension)[i] * eps
        plus, minus = state.plus(delta), state.plus(-delta)
        f, b = model(plus, dt), model(minus, dt)
        dp = (np.subtract(f.position, b.position)) / (2 * eps)
        dv = (np.subtract(f.velocity, b.velocity)) / (2 * eps)
        params = np.subtract(
            list(f.parameters.values()), list(b.parameters.values())
        ) / (2 * eps)
        np.testing.assert_allclose(dp, step.jacobian[:3, i], atol=1e-4)
        np.testing.assert_allclose(np.r_[dv, params], step.jacobian[3:, i], atol=2e-7)
        np.testing.assert_allclose(
            (reading.residual(minus) - reading.residual(plus)) / (2 * eps),
            h[:, i],
            atol=2e-7,
        )
    assert step.noise is not None
    assert np.linalg.eigvalsh(step.noise).min() > -1e-12
    assert np.linalg.norm(step.noise[3:6, 7:]) > 0


def test_transverse_load_and_damped_dynamics() -> None:
    point = _point(True)
    wind = _point(False)
    air = _canopy.LOAD.evaluate(wind, 0.0).acceleration
    lateral = _canopy.LOAD.evaluate(point, 0.0).acceleration - air
    assert np.linalg.norm(lateral) > 0.1
    assert lateral @ air == pytest.approx(0.0, abs=1e-12)
    transition = _canopy._oscillator
    np.testing.assert_allclose(
        transition(0.2) @ transition(0.3), transition(0.5), atol=1e-12
    )
    np.testing.assert_allclose(
        transition(5.5), np.eye(4) * np.exp(-0.08 * 5.5), atol=1e-12
    )


@pytest.mark.parametrize("algorithm", ["ekf", "ckf", "ukf", "hybrid"])
@pytest.mark.parametrize("root", [False, True])
def test_competition(algorithm: MotionAlgorithm, root: bool) -> None:
    bank = study._initial(Mission(), algorithm, root, competing_canopy=True)
    nav = replace(_point(False).without_parameters(), attitude=(1.0, 0.0, 0.0, 0.0))
    modes = tuple(
        replace(m, state=nav) if m.name == Phase.ASCENT else m for m in bank.modes
    )
    bank = replace(bank, modes=modes)
    allowed = (Phase.ENTRY, Phase.CHUTE)
    matrix = friendship._FlightSwitching(
        available=allowed, rates=friendship.FlightRates()
    ).matrix(modes, dt=0.1)
    np.testing.assert_allclose(matrix[0, -3:], 1 / 6)
    load = friendship._CANOPY.evaluate(nav, 0.0).acceleration
    block = study._Block(start=nav, dt=0.1, impulse=0.1 * load)
    post = study._advance(bank, block, allowed, block.model())
    assert [m.name for m in post.modes[-3:]] == [
        "chute/scalar",
        "chute/wind",
        "chute/oscillating",
    ]
    assert [m.state.dimension for m in post.modes[-3:]] == [16, 20, 24]
    assert sum(m.probability for m in post.modes) == pytest.approx(1.0)
    np.linalg.cholesky(post.estimate().covariance)


def test_wind_is_relative_to_rotating_air_and_local_horizontal() -> None:
    point = _point(False)
    p = np.asarray(point.position)
    up = p / np.linalg.norm(p)
    east = np.cross([0.0, 0.0, 1.0], up)
    east /= np.linalg.norm(east)
    north = np.cross(up, east)
    relative = (
        point.velocity
        - np.cross([0.0, 0.0, friendship._SPIN], p)
        - 3 * east
        + 0.5 * north
    )
    expected = (
        -friendship.CANOPY_DRAG
        * friendship._CAPSULE.density(2200.0)
        * np.linalg.norm(relative)
        * relative
    )
    np.testing.assert_allclose(
        _canopy.LOAD.evaluate(point, 0.0).acceleration, expected, rtol=1e-10
    )
    with pytest.raises(ValueError, match="poles"):
        _canopy.LOAD.evaluate(
            replace(point, position=(0.0, 0.0, friendship._R + 1000.0)), 0.0
        )


@pytest.mark.parametrize(
    "case",
    [
        friendship.CanopyStress.NONE,
        friendship.CanopyStress.WIND,
        friendship.CanopyStress.SWING,
    ],
)
def test_mode_selection_from_terminal_descent(case: friendship.CanopyStress) -> None:
    """Use integrated impulses from an inertially stabilized sensor and velocity fixes."""
    bank = _terminal_bank()
    nav = bank.estimate()
    start = dynamics.initial()
    start[:3] = nav.position
    start[3:6] = nav.velocity
    arc = dynamics._arc(
        start, Phase.CHUTE, friendship.Conditions(canopy_stress=case), 200.0
    )
    truth = arc.evaluate(np.arange(0.0, 20.5, 0.5))
    for i, impulse in enumerate(np.diff(truth[dynamics._DV], axis=1).T, 1):
        block = study._Block(start=bank.estimate(), dt=0.5, impulse=impulse)
        bank = study._advance(
            bank,
            block,
            study._observed(bank, block),
            block.model(),
            canopy_force_floor=0.003,
        )
        bank = bank.observe_velocity(truth[dynamics._V, i], std=0.15)
    if case == friendship.CanopyStress.NONE:
        assert bank.dominant.name == "chute/scalar"
    elif case == friendship.CanopyStress.SWING:
        assert bank.dominant.name == "chute/oscillating"
    else:
        # Both augmented models track a changing wind. During a gust
        # require the estimated vector and negligible residual swing.
        assert bank.dominant.name in ("chute/wind", "chute/oscillating")
        assert (
            np.linalg.norm(
                [bank.dominant.state.parameters.get(k, 0.0) for k in _canopy.SWING[:2]]
            )
            < 0.1
        )
        p = bank.dominant.state.parameters
        np.testing.assert_allclose(
            [p["wind_e"], p["wind_n"]],
            [5.0 + 1.5 * np.sin(2 * np.pi * 20.0 / 30.0), 0.0],
            atol=0.35,
        )


def _terminal_bank(*, east_wind: float = 0.0, north_wind: float = 0.0) -> Bank:
    bank = study._initial(
        Mission(), "ekf", False, competing_canopy=True, canopy_noise=1e-5
    )
    radius = friendship._R + 1000.0
    east = friendship._SPIN * radius
    gravity = friendship._MU / radius**2 - friendship._SPIN**2 * radius
    speed = np.sqrt(
        gravity / (friendship.CANOPY_DRAG * friendship._CAPSULE.density(1000.0))
    )
    nav = replace(
        bank.estimate(),
        position=(radius, 0.0, 0.0),
        velocity=(-speed, east + east_wind, north_wind),
        attitude=(1.0, 0.0, 0.0, 0.0),
        accel_bias=(0.0, 0.0, 0.0),
        gyro_bias=(0.0, 0.0, 0.0),
        covariance=np.eye(15) * 1e-8,
    )
    return replace(
        bank,
        modes=tuple(
            replace(m, state=nav, probability=1.0)
            if m.name == Phase.COAST
            else replace(m, probability=0.0)
            for m in bank.modes
        ),
    )


def test_steady_drift_selects_wind() -> None:
    bank = _terminal_bank(east_wind=4.0, north_wind=-1.0)
    nav = bank.estimate()
    radius = nav.position[0]
    gravity = friendship._MU / radius**2 - friendship._SPIN**2 * radius
    for _ in range(12):
        block = study._Block(
            start=bank.estimate(), dt=0.25, impulse=np.array([0.25 * gravity, 0.0, 0.0])
        )
        bank = study._advance(
            bank,
            block,
            study._observed(bank, block),
            block.model(),
            canopy_force_floor=0.01,
        )
        bank = bank.observe_velocity(nav.velocity, std=0.15)
    assert bank.dominant.name == "chute/wind"
    p = bank.dominant.state.parameters
    np.testing.assert_allclose([p["wind_e"], p["wind_n"]], [4.0, -1.0], atol=0.2)


def test_adaptive_release_preserves_phase_mass_and_respects_evidence() -> None:
    bank = _terminal_bank()
    nav = bank.estimate()
    modes = tuple(
        replace(m, state=m.enter(nav), probability=0.5)
        if m.name in ("chute/wind", "chute/oscillating") and m.enter
        else replace(m, probability=0.0)
        for m in bank.modes
    )
    policy = _canopy.CanopySwitching(
        available=(Phase.ENTRY, Phase.CHUTE), rates=friendship.FlightRates()
    )
    fixed = friendship._FlightSwitching(available=policy.available, rates=policy.rates)
    expected = fixed.matrix(modes, dt=0.5)
    actual = policy.matrix(modes, dt=0.5)
    np.testing.assert_allclose(actual.sum(axis=1), 1)
    np.testing.assert_allclose(actual[:, :-3], expected[:, :-3])
    assert np.min(actual) >= 0
    assert actual[-2, -3] > expected[-2, -3]
    assert actual[-1, -2] > expected[-1, -2]
    # A large rate alone supports swing even at its zero crossing.
    swing = modes[-1]
    params = dict(swing.state.parameters, jerk_e=10.0)
    active = (
        *modes[:-1],
        replace(swing, state=replace(swing.state, parameters=params)),
    )
    np.testing.assert_allclose(policy.matrix(active, dt=0.5)[-1], expected[-1])
    np.testing.assert_allclose(policy.matrix(modes, dt=0), fixed.matrix(modes, dt=0))


def test_opening_brake_uses_previous_state() -> None:
    nav = _terminal_bank().estimate()
    bank = study._initial(
        Mission(), "ekf", False, competing_canopy=True, estimate_inflation=True
    )
    state = _canopy.opening(nav)
    state = replace(
        state, parameters=dict(state.parameters, drag=friendship.CANOPY_DRAG)
    )
    modes = tuple(
        replace(m, state=state, probability=1.0)
        if m.name == "chute/inflating"
        else replace(m, probability=0.0)
        for m in bank.modes
    )
    policy = _canopy.CanopySwitching(
        available=(Phase.ENTRY, Phase.CHUTE), rates=friendship.FlightRates()
    )
    settled = policy.matrix(modes, dt=0.1)
    assert settled[-1, -4] > 0
    braking = replace(state, velocity=(-30.0, *state.velocity[1:]))
    held = policy.matrix((*modes[:-1], replace(modes[-1], state=braking)), dt=0.1)
    np.testing.assert_allclose(held[:, -4:-1], 0)
    np.testing.assert_allclose(held[:, -1], settled[:, -4:].sum(axis=1))
    np.testing.assert_allclose(held[:, :-4], settled[:, :-4])


@pytest.mark.parametrize("hz", [0.08, 0.15, 0.325])
def test_swing_evidence_requires_aligned_motion(hz: float) -> None:
    cue = _canopy.SwingEvidence()
    gust = _canopy.SwingEvidence()
    unrelated = _canopy.SwingEvidence()
    time = 0.0
    supported = 0
    # Wind-only acceleration at exactly the same frequency cannot supply
    # the missing angular signature. Orthogonal motion cannot supply it either.
    for i in range(64):
        dt = 0.25 if i % 3 == 0 else 0.5
        angle = 2 * np.pi * hz * (time + dt / 2)
        time += dt
        x = np.array([0.2 * np.cos(angle), 0.0, 0.0])
        omega = np.array([0.02 * np.sin(angle), 0.0, 0.0])
        cue.observe(dt=dt, lateral=x, rate=omega)
        gust.observe(dt=dt, lateral=x, rate=np.zeros(3))
        unrelated.observe(dt=dt, lateral=x, rate=np.roll(omega, 1))
        assert not gust.supported()
        assert not unrelated.supported()
        if time <= 6:
            assert not cue.supported()
        supported += cue.supported()
    assert supported > 10
    for _ in range(30):
        cue.observe(dt=0.5, lateral=np.zeros(3), rate=np.zeros(3))
    assert cue.support_s == 0.0


def test_impulse_is_not_periodic_swing() -> None:
    cue = _canopy.SwingEvidence()
    for i in range(32):
        cue.observe(
            dt=0.5,
            lateral=np.array([1.0, 0.0, 0.0]) * (i == 14),
            rate=np.array([0.03, 0.0, 0.0]) * (i >= 14),
        )
        assert not cue.supported()


def test_coupled_switching_preserves_phase_and_simple_mode_recovery() -> None:
    bank = _terminal_bank()
    modes = bank.modes
    fixed = friendship._FlightSwitching(
        available=(Phase.ENTRY, Phase.CHUTE), rates=friendship.FlightRates()
    )
    policy = _canopy.CanopySwitching(
        available=fixed.available, rates=fixed.rates, support_s=0.5
    )
    original = fixed.matrix(modes, dt=0.5)
    shifted = policy.matrix(modes, dt=0.5)
    assert shifted[-2, -1] > original[-2, -1]
    assert shifted[-3, -1] > original[-3, -1]
    assert np.all(shifted >= 0)
    np.testing.assert_allclose(shifted[:, :-3], original[:, :-3])
    np.testing.assert_allclose(shifted.sum(axis=1), 1.0)
    np.testing.assert_allclose(
        replace(policy, support_s=0.0).matrix(modes, dt=0.5), original
    )

    persistent = replace(policy, support_s=4).matrix(modes, dt=0.5)
    assert shifted[-2, -1] < persistent[-2, -1]
    np.testing.assert_allclose(
        persistent, replace(policy, support_s=30).matrix(modes, dt=0.5)
    )
    np.testing.assert_allclose(persistent[:, :-3], original[:, :-3])
    np.testing.assert_allclose(persistent.sum(axis=1), 1.0)
