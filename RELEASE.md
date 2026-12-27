# Release QuatOps core

The only PyPI target is [quatops](packages/quatops/README.md). Its first
alpha is `0.0.1a0`. Core uses setuptools-scm, so untagged checkouts can
report a development suffix.

[Estimation](packages/quatops-estimation/README.md) is a checkout research
project. Its local version and wheel support reproducible experiments.
It has no publication step or release tag.

1. Configure the PyPI trusted publisher for `release.yml` and the
   `pypi-quatops` GitHub environment. Restrict deployments to reviewed
   core tags and set environment reviewers.
2. Review the [core changelog](packages/quatops/CHANGELOG.md) and CI at
   the intended commit. After approval, tag that commit with the canonical
   version prefixed by `v`, such as `v0.0.1a0`. A tag alone never publishes.
3. Manually dispatch **Release QuatOps core** on the tag with `publish`
   disabled. Inspect the wheel and source archive. The workflow checks the
   name, version and contents of the upload directory.
4. When authorized, dispatch again on the same tag with `publish` enabled.
   That run rebuilds, checks and uploads its own artifacts. Confirm the
   release on PyPI and smoke-test a fresh installation.
