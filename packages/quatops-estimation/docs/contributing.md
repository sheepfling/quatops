# Develop the estimator

Use Python 3.12 or newer. Run these commands from the repository root.

| Goal | Command |
|---|---|
| Editable checks with no sensor simulator | `python3.12 -m scripts.ci --package quatops-estimation quick` |
| Focused test after setup | `packages/quatops-estimation/.venv/bin/python -m pytest -q packages/quatops-estimation/tests/test_angular.py` |
| Test clean local wheels and base installation | `python3.12 -m scripts.ci --package quatops-estimation` |
| Test against the declared minimum core release | `python3.12 -m scripts.ci --package quatops-estimation minimum` |
| Run [external simulations](../../../qualification/README.md) | `python3.12 -m scripts.ci qualification` |

The quick environment lives under this package. Recreate it after changing
dependencies. The isolated check uses a fresh temporary environment. It
executes each walkthrough track in a clean interpreter before installing
test extras. Keep complete Python fences in the [walkthroughs](../README.md#walkthroughs)
and use text fences for partial fragments.

## Add a public model

1. Follow the [Python policy](../../quatops/docs/contributing/PYTHON_ENGINEERING.md).
   Use core's public operations. Keep sensor generation in qualification.
2. Add tests here for predictions, covariance, invalid inputs and numerical limits.
   Check a [custom model](verification.md) against independent references.
3. Declare exports, update the [catalog](catalog.json) and link a runnable guide.
   Record supported changes in the [changelog](../CHANGELOG.md).

## Research scope

Keep the local distribution independently installable so experiments can
exercise the same imports outside the checkout. Record the commit and sensor
settings with results. The package version alone cannot identify a study.

The optional minimum check installs the exact core floor from the configured
index. Before core is published, set `PIP_FIND_LINKS` to a directory with
the matching core wheel. This check is independent of core publication.
