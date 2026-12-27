# Changelog

## 0.0.1a0 (local research version)

Initial attitude and gyro bias MEKF with vector and attitude observations,
Solà, closed-form, Van Loan and compiled covariance propagation.

- Added per-mode measurement factories to navigation `Bank.update` for
  observations whose noise depends on the predicted hypothesis.
- Added optional Pydantic v2 navigation and switching documents, a runnable
  navigation example, gyro controls and conditional parameter diagnostics.
- Added named discrete matrices, continuous-time generators, dwell times,
  scheduled and state-dependent switching to both IMM banks. Compatible
  navigation hypotheses can retain their joint covariance via `state_group`.
- Fixed reuse of stale switching matrices after replacing a validated
  policy through a shallow or deep configuration copy.
- Added scalar parameter dynamics, including piecewise OU restoration,
  and a callable contract for custom scalar laws.
- Added joint body thrust and mass estimation, rotating loads with shared
  gyro noise, and configurable layered atmospheric density. Navigation
  predictions with body loads now account for rotation within the interval.
- Added composable forces, including central gravity, optional J₂, uniform
  gravity, prescribed body thrust and CSAC/CVAC in a rotating exponential
  atmosphere. RK4 propagates the joint position and velocity derivatives.
- Added the optional `ensemble` extra for paired Monte Carlo comparisons,
  terminal consistency statistics, divergence intervals and filter timings.
- Added custom history replay with posterior NEES, pre-gate NIS, settling time,
  covariance conditioning and local observability diagnostics.
- Added opt-in `quatops_estimation.verification` checks for custom state spaces,
  process and observation models, Davis partitions and predictive moments.
- Added optional `max_nis` rejection for vector and attitude measurements.
  Rejected observations return the prior state by identity.
- Added `quatops_estimation.eskf` with 15 error coordinates, known world
  gravity, position, velocity and attitude aiding, and Solà and Van Loan
  covariance propagation.
- Added an optional independent world acceleration prior with known jerk,
  uncertainty weighting and NIS fallback to IMU-only prediction.
- Added callable translation process noise, built-in CWCV, CWCA and CWCJ
  spectral densities, and explicit residual acceleration augmentation for jerk.
- Added `eskf.predict_motion` with callable translation models, discrete
  Jacobians and model-specific covariance. Included wind-relative quadratic
  drag and a planar rear-axle kinematic bicycle.
- Added full-covariance GPS antenna, world velocity and star-tracker
  observations, custom measurement models, innovation diagnostics and IMM
  measurement updates with optional per-mode gating.
- Added generic square-root prediction, projection and observation updates
  for user-defined state spaces, controls and noise laws. Davis partitions
  now belong to the model, including navigation and IMM applications.
- Added a generic IMM bank with explicit common-state and sensor maps.
  The existing navigation bank shares its probability and covariance mixing.
- Added `filtering.as_estimate` for using full or square-root navigation
  estimates with generic inference and IMM models.
- Added optional `on_mode` diagnostics to generic and navigation IMM updates.
  Callers can inspect each active mode's innovation and gate decision.
- Added `SensorConfig.initialize(bank)` for attaching sensor assumptions
  to custom banks, a `bicycle` motion option for JSON documents,
  `grouped_transition` for group-balanced switching and
  `model_for` for binding interval controls after mixing.
- Fixed prediction roundoff that could push a destination probability above
  one during a complete handoff or accumulate through long sensor outages.
