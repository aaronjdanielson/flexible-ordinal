# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[semantic versioning](https://semver.org/) (while below 1.0, minor versions may
change the API).

## [Unreleased]

## [0.3.0] - 2026-12-12

First release on PyPI.

### Fixed

- `stratified_split` no longer leaves a held-out split empty for a category that
  has enough rows to reach every split. With the default 60/20/20 fractions, a
  category with 3–6 rows previously received no validation rows (for example
  3/0/2 instead of 3/1/1). Allocations that were already valid are unchanged, as
  is the random stream, so only the rows of such categories move. Among the
  bundled benchmarks this affects `esl` category 9 and `wine_white` category 9;
  results reported for those two datasets were produced with the v0.2.0 splits.
- Checkpoints whose `classes` were NumPy scalars (as `sorted(set(y))` produces
  from an array) could be saved but not loaded. Labels are now stored as plain
  Python values.
- `GBMPredictor.predict_log_proba(X)` ignored `X` and returned the stored test
  predictions, so evaluating on other rows silently scored the wrong ones. It now
  predicts for `X`.
- The multiclass GBM helper selected the ensemble size with a meaningless loss
  for two-category problems, and failed on string labels.
- GBM helpers now honor `max_iter` exactly; values below 25 or not divisible by
  25 were previously rounded.
- Two tests failed in a fresh checkout because their subprocesses could not
  import the uninstalled package.

### Added

- `OrdinalClassifier`, a scikit-learn-style estimator: `fit(X, y)` holds out a
  stratified validation share (or takes `X_val` and `y_val`), and the estimator
  provides `predict`, `predict_proba`, `predict_log_proba`, `predict_cdf`,
  `predict_expected`, `sample`, and `score` (mean log-likelihood). It supports
  `get_params`/`set_params`, `clone`, `Pipeline`, `GridSearchCV`, and
  cross-validation, and passes scikit-learn's estimator checks except two
  documented ones, without depending on scikit-learn. Integer labels and ordered
  pandas Categoricals need no `classes=`.
- `select_head` and `HeadSelection`: fit several heads on the same split and
  keep the one with the lowest validation NLL. `OrdinalClassifier(head="auto")`
  or a list of heads does the same.
- Sample weights: `sample_weight` and `sample_weight_valid` in `fit`,
  `sample_weight` in `OrdinalClassifier.fit` and `score`, and an optional
  `sample_weight` argument in every loss in `LOSSES`. Unweighted fits are
  unchanged.
- `optimizer` and `optimizer_options` in `fit` and `OrdinalClassifier`: Adam
  (still the default), AdamW, SGD, RMSprop by name (see `OPTIMIZERS`), or any
  `torch.optim.Optimizer` class.
- `verbose` in `fit` and `OrdinalClassifier` prints the training objective and
  validation NLL every `verbose` epochs.
- `Predictor.predict_expected`: the expected value of numeric category scores.
- `batch_size` in every `Predictor` prediction method, not only
  `predict_log_proba`.
- User-guide sections on the estimator, choosing a head, sample weights,
  optimizers, and reading the coefficients of a linear proportional-odds model.
- `adjacent` head: adjacent-category logits with one shared score (proportional
  adjacent odds), the third classical ordinal family beside the cumulative and
  continuation-ratio models.
- `log_concave` head: every conditional category distribution is discrete
  log-concave, hence unimodal, with an input-dependent shape. It is Yamasaki's
  (2022) ORD-ACL model with softplus in place of exp. It contains the binomial
  family (with decrements that do not depend on the input) and is closed under
  reversing the category order.
- `s_concave` head: the log-concave head with one learned global shape
  parameter `head.shape` < 0. Category weights are the Tsallis q-exponential
  (1 + s w)^(1/s) of a concave sequence, so every distribution is discrete
  s-concave and unimodal, with tails that can be heavier than log-concave. It
  tends to the log-concave head as s -> 0.
- The new heads are in the `benchmarks/compare.py` configurations.
- `benchmarks/simulate.py`: a known-probability simulation over 11 conditional
  shapes, scoring each head by its expected KL divergence from the truth.
- `FitResult.stop_reason` (`"patience"` or `"max_epochs"`) and
  `FitResult.epochs_run`.
- Top-level exports `calibration`, `score_predictions`, and `__version__`.
- GBM helpers: `X_test` is optional, and `GBMPredictor.predict_proba`.
- Distribution on PyPI: `pip install flexible-ordinal`.
- Type hints on the public API, checked with mypy, and a `py.typed` marker.
- Continuous integration (lint, type checking, tests on Linux and macOS and with
  the oldest supported NumPy, PyTorch, and scikit-learn, and sdist and wheel
  checks) and a release workflow that publishes to PyPI through trusted
  publishing and attaches the distributions and compiled reports to each GitHub
  Release.
- `CONTRIBUTING.md`, `CITATION.cff`, and topic pages under `docs/`.

### Changed

- Invalid `head_options` raise `ValueError` naming the head, rather than a
  `TypeError` from its constructor.
- Input-validation errors name the offending argument (`X_valid`, `y_train`, ...)
  and list labels that are not among `classes`. They also say what is wrong
  with a non-matrix, empty, complex, sparse, text, or non-finite `X`; sparse
  input raises `TypeError`.
- `Predictor.predict` rejects an unknown `rule` before computing predictions.
- With `download=False`, a cached dataset that fails its checksum is kept for
  inspection and reported as such, rather than deleted and reported as missing.
- `calibration` rejects a non-positive or non-integer `n_bins`.
- `HEADS` and `LOSSES` are read-only mappings.
- Weight decay now excludes every input-independent head parameter (the
  proportional-odds cutpoint gaps, as before, and the new adjacent-category
  intercepts). Optimization of the existing heads is unchanged.
- The GBM Frank–Hall `history` has one entry per threshold, including an empty
  list for a threshold with no training rows on one side.
- The minimum supported PyTorch is 2.3, the first release built against NumPy 2.
- Code is formatted and linted with Ruff.
- Development tools moved from the `dev` extra to the `dev` dependency group
  (PEP 735), so they are no longer part of the published package metadata.
  Install them with `pip install -e '.[benchmark]' --group dev` (pip 25.1 or
  later).

### Removed

- Internal planning notes and a superseded benchmark write-up from `docs/`.

## [0.2.0]

### Added

- Probability heads `cumulative` (ONTRAM-style), `continuation` (CORN-style), and
  `softmax`, alongside `proportional_odds`, sharing one feature network.
- Training objectives `cumulative_bce` and `rps`, alongside `nll`; checkpoint
  selection always uses validation NLL.
- `score_predictions` and `calibration` for saved predictions.
- Benchmark datasets with checksum-verified downloads, and `stratified_split`.
- Optional gradient-boosting baselines (`flexible_ordinal.gbm`, `benchmark` extra).
- Benchmark runner `benchmarks/compare.py`.

### Changed

- Checkpoint format 2 records the head and parameter dtype; format-1 checkpoints
  from v0.1.0 are migrated on load.
- Feature centering and scaling run in float64.

## [0.1.0]

- Initial nonlinear proportional-odds model with exact categorical likelihood,
  CPU training with validation early stopping, prediction, evaluation, and
  checkpoints.

[Unreleased]: https://github.com/aaronjdanielson/flexible-ordinal/compare/v0.3.0...HEAD
[0.3.0]: https://github.com/aaronjdanielson/flexible-ordinal/releases/tag/v0.3.0
