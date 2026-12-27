# Verify a custom model

[Estimator guide](../README.md#walkthroughs) · [API index](API.md)

Continue from [Custom state spaces and Davis partitions](inference.md) in the same session.

Start with one representative prior, control interval and measurement. These
checks ship with the estimator and run only when called. Continue the [motor example](inference.md) in a test or an interactive session.

```python
from quatops_estimation.verification import verify_observation, verify_process

report = verify_process(
    motor, model=Motor(), control=0.5, dt=0.1, noise=disturbances, algorithm="hybrid",
)
report.assert_valid()
verify_observation(predicted_motor, SpeedReading(measured=5.1)).assert_valid()
```

- Run `verify_space(prior)` on its own to isolate injection, difference and
  reset transport. Both model checks include it. Use deterministic callbacks
  since checks evaluate them repeatedly. Invalid covariance inputs, dimensions
  and chart excursions raise directly.
- Supplied Jacobians are compared with centered differences even when the
  selected algorithm skips them. Observation derivatives describe the
  prediction. Use residuals in fixed coordinates across samples. For a
  prior-local attitude sensor, center the reading at the prior for this test.
- Declared Davis partitions are probed for omitted dependencies, conditional
  affinity and any supplied linear response. Include correlated priors and
  repeat at several operating points. Adjust `Settings(radius=...)` to keep
  local probes inside the chart.
- Inspect `report.checks` for the worst component index and error ratio per
  comparison. Ratios above one fail. Defaults allow an absolute error of
  1e-7 plus 1e-5 times the expected magnitude. Sampling checks add five
  estimated standard errors per component over 2,048 Gaussian prior draws
  with seed zero. Pass `settings=Settings(samples=8192, seed=42)` from
  `quatops_estimation.verification` to repeat with a larger sample.

Sampling compares the selected rule's predictive mean and covariance against
direct propagation or residual evaluation, subtracting independent additive
noise from the filter covariance. A failure can reveal approximation error
even with correct derivatives. Compare rules and prior scales before changing
tolerances. These local checks cannot establish physical accuracy, noise
calibration or long-run consistency. Use independent truth and the
[replay studies](../../../qualification/README.md) for those questions.

## Replay a custom model against truth

Use `verification.replay` when you have a sequence of controls, independent
truth and sensor readings. For the motor from [the custom process](inference.md), a control of 0.25 balances
drag at speed 5. Here the sensor has a fixed drift of 0.04. Truth is used
only for scoring.

```python
from quatops_estimation.verification import Epoch, replay

rng = np.random.default_rng(41)
epochs = (
    Epoch(
        dt=0.1, control=0.25, truth=np.array([5.0, 0.04]),
        measurements=(SpeedReading(measured=5.04 + rng.normal(scale=0.2)),),
    )
    for _ in range(100)
)
trace = replay(motor, epochs, model=Motor(), algorithm="hybrid", update_algorithm="ekf")
last = trace.steps[-1]
print(last.nees, last.innovations[0].nis, last.covariance_condition)
print(trace.observable_rank, trace.singular_values, trace.settled_at([0.1, 0.1]))
```

- Supply a nonempty iterable. Each epoch predicts for `dt` seconds with the
  given control, applies readings in order and then compares against end
  truth. Omit measurements during outages. Pass `noise=` for process noise
  and `max_nis=` for a common gate. The final estimate is `trace.final`.
- `step.error` is truth relative to the posterior in local error order.
  `settled_at` returns the earliest epoch from which all errors stay within
  per-axis absolute bounds through the final sample, or `None` if outside
  at the end. Check the duration of that interval before declaring convergence.
- Normalized estimation error squared (NEES) has nominal expectation equal
  to the local dimension under a calibrated Gaussian model. A numerically
  rank-deficient factor gives `nees=None` and infinite covariance condition.
  Each innovation retains its pre-gate NIS, dimension and acceptance. Compare
  the same epoch across independent trials for calibration. Successive
  posterior errors within one run are correlated.
- Local observability uses the stacked accepted sensor Jacobians multiplied
  by cumulative state transitions along a separate open-loop trajectory.
  Callbacks must be deterministic. The unweighted singular values depend on
  units and linearization. Use `rank_rtol` to investigate weak directions or
  finite-difference noise. Full rank alone cannot establish global observability
  or good conditioning.

## Compare filter rules

Install the optional SciPy dependency with
`python -m pip install './packages/quatops-estimation[ensemble]'` after
installing the core package. The [attitude example](../../../qualification/attitude_ensemble.py)
shows a complete simulation. To adapt the motor example above, supply a
function that draws a fresh prior and a repeatable sequence of epochs.

```text
from quatops_estimation.ensemble import Trial, compare

def generate(rng):
    drift = rng.normal(scale=0.1)
    return Trial(prior=motor, epochs=[
        Epoch(dt=0.1, control=0.25, truth=np.array([5.0, drift]),
              measurements=(SpeedReading(measured=5 + drift + rng.normal(scale=0.2)),))
        for _ in range(100)
    ])

rows = compare(generate, model=Motor(), trials=64, seed=41,
               limits=[0.5, 0.3], update_algorithm="ekf")
for row in rows:
    print(row.algorithm, row.nees, row.nis, row.divergence_rate, row.median_filter_seconds)
```

Use the supplied random generator for every draw. Each method receives the
same trial. By default EKF, CKF, UKF and Davis hybrid use matching prediction
and update rules. Specify a common update rule to isolate prediction as
above. Omit hybrid with `algorithms=("ekf", "ckf", "ukf")` if partitions are
unavailable. Keep state units, terminal time, sensor order and dimensions
fixed across trials.

- Terminal mean NEES and each terminal sensor's pre-gate mean NIS include
  nominal 95% chi-square reference ranges. These are individual checks.
  NEES is unavailable if any terminal covariance loses rank. No terminal
  readings gives an empty NIS tuple.
- Any posterior axis crossing its absolute limit counts once per trial.
  The report includes an exact 95% binomial confidence interval. Reproduce
  an ID from `diverged_trials` with the same seed, `first_trial=id` and
  `trials=1`. Exceptions stop comparison and carry the failing seed and ID.
- Timing is median wall time per history for prediction and update calls.
  Simulation, observability and scoring are excluded. Compare on the same
  machine under similar load.
