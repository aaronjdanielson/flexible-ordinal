# Contributing

Bug reports, questions, and pull requests are welcome. Please open an issue
before starting a large change, so the design can be discussed first.

## Development setup

```bash
git clone https://github.com/aaronjdanielson/flexible-ordinal.git
cd flexible-ordinal
python -m pip install -e '.[dev,benchmark]'
```

The `dev` extra installs pytest, ruff, and build; `benchmark` installs
scikit-learn for the gradient-boosting baselines and their tests. Ruff is pinned
to the version CI uses, because its rules and formatting change between
releases; run it as `python -m ruff` so a different `ruff` on your `PATH` is not
picked up instead.

## Checks

Run these before opening a pull request; CI runs the same checks.

```bash
python -m ruff check .            # lint
python -m ruff format --check .   # formatting (run `python -m ruff format .` to apply)
python -m pytest        # tests
```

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
| `heads.py` | Six probability parameterizations and normalization checks |
| `losses.py` | NLL, cumulative BCE, and normalized RPS |
| `data.py` | Numeric input validation and explicit label-to-rank mapping |
| `train.py` | Minibatch optimization, validation history, checkpoint selection |
| `predict.py` | Probability predictions, decision rules, conditional sampling |
| `evaluate.py` | Predictive scores, saved-prediction scoring, reliability bins |
| `io.py` | Prediction checkpoint serialization |
| `datasets.py` | Dataset specifications, downloads, verification, splitting |
| `gbm.py` | Optional gradient-boosting comparison helpers |

`benchmarks/compare.py` is experiment orchestration and is deliberately not part
of the installed package; it ships in the source distribution so the test suite
runs from an unpacked sdist. `examples/` contains runnable usage examples.

## License

By contributing, you agree that your contributions will be licensed under the
[MIT License](LICENSE).
