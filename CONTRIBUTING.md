# Contributing

Bug reports, questions, and pull requests are welcome. Please open an issue
before starting a large change, so the design can be discussed first.

## Development setup

```bash
git clone https://github.com/aaronjdanielson/flexible-ordinal.git
cd flexible-ordinal
python -m pip install --upgrade pip   # dependency groups need pip 25.1 or later
python -m pip install -e '.[benchmark]' --group dev
```

The `dev` dependency group installs pytest, ruff, mypy, and build; the
`benchmark` extra installs scikit-learn for the gradient-boosting baselines and
their tests. The groups are defined in `pyproject.toml` and are not part of the
published package. Ruff and mypy are pinned to the versions CI uses, because
their rules change between releases; run them as `python -m ruff` and
`python -m mypy` so that a different copy on your `PATH` is not picked up
instead.

## Checks

Run these before opening a pull request; CI runs the same checks.

```bash
python -m ruff check .            # lint
python -m ruff format --check .   # formatting (run `python -m ruff format .` to apply)
python -m mypy                    # type checking (configured in pyproject.toml)
python -m pytest                  # tests
```

CI also runs the tests on Python 3.10 with the oldest NumPy, PyTorch, and
scikit-learn that `pyproject.toml` allows, so raising a feature above those
minimums means raising the minimum in `pyproject.toml` as well.

Tests that download the benchmark datasets are skipped by default. To run them:

```bash
FLEXIBLE_ORDINAL_NETWORK_TESTS=1 python -m pytest
```

## Building the technical reports

The methods note and results report are standalone LaTeX files in `docs/` and
need no `.bib` files or images. From the repository root:

```bash
mkdir -p output/pdf
for doc in ordinal_methods ordinal_results; do
  pdflatex -halt-on-error -interaction=nonstopmode -output-directory=output/pdf "docs/$doc.tex"
  pdflatex -halt-on-error -interaction=nonstopmode -output-directory=output/pdf "docs/$doc.tex"
done
```

`output/` is ignored by git; release PDFs are attached to GitHub releases.

## Pull requests

- Keep each pull request focused on one change.
- Add or update tests for any change in behavior. Numerical changes should
  include a test at the relevant extreme values, not only typical inputs.
- Update the documentation in `README.md` or `docs/` when public behavior
  changes.
- Add a line under **Unreleased** in [CHANGELOG.md](CHANGELOG.md), in the
  appropriate *Added*, *Changed*, *Fixed*, or *Removed* section. Call out
  anything that changes fitted results, splits, or checkpoint compatibility.
- Do not commit data files, model artifacts, or compiled PDFs.

## Package layout

Package modules live in `src/flexible_ordinal/`.

| Module | Responsibility |
| --- | --- |
| `model.py` | Shared feature network, scaling buffers, and selected head |
| `mlp.py` | Configurable hidden layers and feature network settings |
| `_encoder.py` | Custom module construction, output validation and checkpoint layout |
| `categorical.py` | Predictor vocabularies and encoding of mixed numeric and categorical inputs |
| `heads.py` | Eight probability parameterizations and normalization checks |
| `laplace.py` | Conditional head MAP, observed Hessian and posterior parameter draws |
| `losses.py` | NLL, cumulative BCE, and normalized RPS |
| `data.py` | Numeric input and weight validation, explicit label-to-rank mapping |
| `train.py` | Minibatch optimization, validation history, checkpoint selection |
| `selection.py` | Choosing a head by validation NLL |
| `estimator.py` | The scikit-learn-style `OrdinalClassifier` |
| `predict.py` | Probability predictions, decision rules, conditional sampling |
| `evaluate.py` | Predictive scores, saved-prediction scoring, reliability bins |
| `io.py` | Prediction checkpoint serialization |
| `datasets.py` | Dataset specifications, downloads, verification, splitting |
| `gbm.py` | Optional gradient-boosting comparison helpers |

`benchmarks/compare.py` and `benchmarks/simulate.py` are experiment
orchestration and are deliberately not part of the installed package; they ship
in the source distribution so the test suite runs from an unpacked sdist.
`examples/` contains runnable usage examples.

## Releasing (maintainers)

Releases are published to PyPI from GitHub Actions with
[trusted publishing](https://docs.pypi.org/trusted-publishers/), so no API token
is stored anywhere. The `Release` workflow builds the wheel and sdist once,
publishes them with digital attestations, and attaches the same files and the
compiled reports to the GitHub release.

1. Choose the version `X.Y.Z` ([semantic versioning](https://semver.org/); while
   below 1.0, a minor version may change the API).
2. Set it in `src/flexible_ordinal/__init__.py` (`__version__`), in
   `CITATION.cff` (`version`, and `date-released` as `YYYY-MM-DD`), and in the
   BibTeX entry in `README.md`.
3. In `CHANGELOG.md`, rename **Unreleased** to `## [X.Y.Z] - YYYY-MM-DD`, start a
   new empty **Unreleased** section above it, and add a link reference for the
   new version. `tests/test_metadata.py` fails until steps 2 and 3 agree.
4. If a report's `.tex` source changed since its PDF was last built, rebuild the
   PDF in `docs/` ([instructions](docs/README.md#technical-reports)). The README
   and docs link to those committed files.
5. Commit, push to `main`, and wait for CI to pass.
6. Optionally, rehearse on TestPyPI: run the `Release` workflow manually with
   *Publish to TestPyPI* selected. TestPyPI accepts each version only once.
7. Create a GitHub release from `main` with the tag `vX.Y.Z`, using the
   changelog section as the release notes. The workflow refuses a tag that does
   not match `__version__`.

One-time setup: on PyPI (and TestPyPI, for rehearsals), add a trusted publisher
for owner `aaronjdanielson`, repository `flexible-ordinal`, workflow
`release.yml`, and environment `pypi` (`testpypi` on TestPyPI). Before the first
upload this is a *pending* publisher; it does not reserve the project name, so
publish soon after creating it. In the repository settings, give the `pypi`
environment a required reviewer, so that every upload waits for approval.

## License

By contributing, you agree that your contributions will be licensed under the
[MIT License](LICENSE).
