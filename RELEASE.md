# Release one distribution

Each package has its own version, changelog and PyPI environment. A release
of one package leaves the other unchanged.

| Package | Version source | Release tag | GitHub environment |
|---|---|---|---|
| [quatops](packages/quatops/README.md) | setuptools-scm | `v<version>` | `pypi-quatops` |
| [quatops-estimation](packages/quatops-estimation/README.md) | [pyproject.toml](packages/quatops-estimation/pyproject.toml) | `quatops-estimation-v<version>` | `pypi-quatops-estimation` |

The first alpha for each project is `0.0.1a0`. Release core first using
`v0.0.1a0`, then the estimator using `quatops-estimation-v0.0.1a0`.
Untagged core checkouts can report a development suffix.

1. Configure the corresponding PyPI trusted publisher for `release.yml`
   and its GitHub environment. Restrict deployment to the intended release
   tags and set reviewers for that environment.
2. Review the package changelog and CI at the intended commit. For estimation,
   check that the declared core floor is published and run
   `python3.12 -m scripts.ci --package quatops-estimation minimum`.
3. After approval, tag the reviewed commit using the matching prefix and
   canonical Python version. Pushing a tag alone never publishes.
4. Manually dispatch **Release one Python package** on that tag with
   `publish` disabled. Inspect the wheel and source archive. The workflow
   checks the package name and version against the tag.
5. When authorized to publish, dispatch again on the same tag with
   `publish` enabled. That run rebuilds, checks and uploads its own artifacts.
   Confirm the resulting release on PyPI and smoke-test a fresh installation.
