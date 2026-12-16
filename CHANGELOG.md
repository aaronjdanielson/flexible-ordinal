# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[semantic versioning](https://semver.org/) (while below 1.0, minor versions may
change the API).

## [Unreleased]

## [0.3.1] - 2026-12-15

### Added

- A Zenodo DOI in `CITATION.cff` and the README, with a DOI badge.

### Changed

- `adjacent` fits start at the training category frequencies, as
  `proportional_odds` fits already did: the score layer's weights start at zero,
  its bias at the log ratio of the first two category counts, and the
  intercepts at the remaining adjacent log ratios, so training begins from the
  marginal distribution rather than equal probabilities. Fitted adjacent models
  therefore differ from those of 0.3.0 with the same seed.
  `frequency_init=False` restores the previous start. In the benchmark guide's
  orientation run, whose `adjacent` rows are rerun with the new start, its test
  NLL falls on six of the seven datasets.

## [0.3.0] - 2026-12-15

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
- `stratified_split` silently dropped the rows of a label missing from
  `classes`, and put rows in several splits when `classes` repeated a label. It
  now rejects both, along with non-finite fractions and a non-vector `y`, and
  returns every row exactly once.
- A model built with NumPy architecture arguments, such as
  `hidden_dims=np.array([8, 4])` or `head=np.str_("softmax")`, saved a
  checkpoint that could not be loaded. Sizes and names are now stored as plain
  Python values, and fractional sizes are rejected.
- `save` wrote a checkpoint for a model whose feature network had been
  replaced, and `load` rebuilt the built-in network in its place, changing the
  predictions. `save` now refuses any model it could not rebuild.
- NumPy views with negative strides, such as `X[::-1]` or reversed probability
  columns, raised an error in fitting, prediction, `score_predictions`, and
  `calibration`.
- `cumulative_bce` returned NaN when a category had exactly zero probability on
  the side of a boundary not observed. `rps` now computes the squared error
  above the observed category from the survival probability, which keeps its
  precision when the cumulative probability rounds to one.
- `benchmarks/compare.py` recorded the selected boosting ensemble size as both
  `best_epoch` and `epochs_run`, and flagged a boosting run as budget-limited
  only when the selected size equalled the cap. `epochs_run` is now the largest
  size evaluated, records carry a `stop_reason` (per threshold for Frank–Hall),
  and `budget_limited` means the search reached the cap. GBM predictions are
  unchanged.
- Documentation: the adjacent-category log probabilities are affine in the
  score only as log ratios, `log(p_k / p_1)`, and the anchoring shift subtracts
  from the intercepts; the log-concave head's comparison with softmax is a
  predictive comparison under a stronger restriction than unimodality; the
  s-concave shape parameter is a learned deformation, not an identified tail
  index; and the calibration summaries have no generic small-sample floor.

### Added

- `OrdinalClassifier`, a scikit-learn-style estimator: `fit(X, y)` holds out a
  stratified validation share (or takes `X_val` and `y_val`), and the estimator
  provides `predict`, `predict_proba`, `predict_log_proba`, `predict_cdf`,
  `predict_expected`, `sample`, and `score` (mean log-likelihood). It supports
  `get_params`/`set_params`, `clone`, `Pipeline`, `GridSearchCV`, and
  cross-validation, and passes scikit-learn's estimator checks except two
  documented ones, without depending on scikit-learn. Integer labels and ordered
  pandas Categoricals need no `classes=`. `head_results_` records every
  candidate head's validation NLL, best epoch, epochs run, and stop reason, and
  `fit` issues a `ConvergenceWarning` when the epoch limit, rather than early
  stopping, ended any candidate's training.
- `ordinal_scorer`: scikit-learn scorers for the `evaluate` metrics that read
  probability columns in the category order. scikit-learn's own probability
  scorers, such as `"neg_log_loss"`, assume sorted labels and misread string
  labels that are not in alphabetical order.
- `evaluate` accepts a fitted `OrdinalClassifier`, or a Pipeline ending in one.
- `select_head` and `HeadSelection`: fit several heads on the same split and
  keep the one with the lowest validation NLL. `OrdinalClassifier(head="auto")`
  or a list of heads does the same.
- Sample weights: `sample_weight` and `sample_weight_valid` in `fit`,
  `sample_weight` in `OrdinalClassifier.fit` and `score`, and an optional
  `sample_weight` argument in every loss in `LOSSES`. Training minimizes the
  weighted mean loss over the training rows: each minibatch's loss is scaled by
  the training rows' mean weight, not normalized by the batch's own total,
  which would give every batch equal influence and cancel the weights in
  one-row batches. Unweighted fits are unchanged.
- `optimizer` and `optimizer_options` in `fit` and `OrdinalClassifier`: Adam
  (still the default), AdamW, SGD, RMSprop by name (see `OPTIMIZERS`), or any
  `torch.optim.Optimizer` class.
- `verbose` in `fit` and `OrdinalClassifier` prints the training objective and
  validation NLL every `verbose` epochs.
- `Predictor.predict_expected`: the expected value of numeric category scores.
- `batch_size` in every `Predictor` prediction method, not only
  `predict_log_proba`.
- User-guide sections on the estimator, scikit-learn pipelines and scoring,
  choosing a head, sample weights, optimizers, reading the coefficients of a
  linear proportional-odds model, and attaching a head to a custom PyTorch
  encoder. The guide's and README's examples run in CI.
- `GBMPredictor.stages_run`, `stop_reason`, and, for Frank–Hall, `thresholds`.
- A configurable feature network in `fit`, `select_head`, and
  `OrdinalClassifier`: per-layer widths or a repeated width and depth
  (`n_layers`), layer or batch normalization, the activation, dropout, and
  residual connections (`residual=True`, with a learned projection where the
  width changes). The defaults keep the two 32-unit SiLU layers.
- `categorical_features`: learned embeddings for string or integer predictors.
  Each vocabulary comes from the training rows only, and unseen values receive
  a zero vector. `feature_gates`: one learned sigmoid multiplier per selected
  input column. `examples/train_mixed.py` shows both.
- `encoder=` in `fit`, `select_head`, `OrdinalClassifier`, and `OrdinalModel`:
  a PyTorch module, or a factory taking the input width, that replaces the
  built-in MLP while the package keeps preprocessing, training, early
  stopping, head selection, and prediction. Each fit and each candidate head
  trains its own copy, so the supplied module is unchanged, and frozen
  parameters stay frozen. The fitted estimator exposes the module as
  `encoder_`. `examples/train_custom.py` shows the workflow.
- `laplace=True` (or a `LaplaceConfig`) in `fit`, `select_head`, and
  `OrdinalClassifier`: after checkpoint selection, a full-covariance Laplace
  approximation to the selected head's posterior, with the fitted encoder held
  fixed and a Gaussian prior on the raw head parameters. Every head supports it.
  `predict_posterior_proba`, `sample_posterior_proba`, and
  `sample_posterior_predictive` give averaged probabilities, probability draws,
  and outcome draws in which each draw shares one sampled head across all
  rows. `Predictor.fit_laplace` adds the approximation to an existing fit, and
  the estimator exposes it as `posterior_`. `examples/train_bayesian.py` shows
  the workflow.
- Checkpoint format 3 records the feature-network settings and the categorical
  vocabularies (`Predictor.categories`). For a custom encoder it stores the
  weights and the module's layout but not its code, and
  `load(path, encoder=...)` takes the same module or factory again and checks
  its layout. A fitted head posterior is saved with the model. `load` still
  reads formats 1 and 2.
- `adjacent` head: adjacent-category logits with one shared score (proportional
  adjacent odds), the third classical ordinal family beside the cumulative and
  continuation-ratio models.
- `log_concave` head: every conditional category distribution is discrete
  log-concave, hence unimodal, with an input-dependent shape. It is Yamasaki's
  (2022) ORD-ACL model with softplus in place of exp. It contains the binomial
  family (with decrements that do not depend on the input), and its family of
  distributions is closed under reversing the category order.
- `s_concave` head: the log-concave head with one learned global shape
  parameter `head.shape` < 0. Category weights are the Tsallis q-exponential
  (1 + s w)^(1/s) of a concave sequence, so every distribution is discrete
  s-concave and unimodal, with tails that can be heavier than log-concave. It
  tends to the log-concave head as s -> 0.
- `interlacing` head: one gate per boundary in a binary search over the
  categories, averaged in closed form over random split orders (Kerov's
  transition measure). Unlike `continuation`, it is the same model in either
  category order. The mean rank is 1 plus the sum of the gates, and the
  log-likelihood separates by boundary. `docs/user-guide.md` now fits every
  head on the same MLP blocks.
- The new heads are in the `benchmarks/compare.py` configurations and the
  `benchmarks/simulate.py` study, which adds an interlacing scenario.
  `docs/benchmarks.md` reports an orientation run of all ten neural
  configurations on the seven datasets.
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
- Examples: `sklearn_pipeline.py` (pipeline, cross-validation, and grid search),
  `compare_heads.py` (every head on a public benchmark, with a reliability
  table), and `custom_loop.py` (a head on a convolutional network in a custom
  PyTorch loop), with an index in `examples/README.md`. CI runs every example.
- The compiled methods note and results report, as PDFs in `docs/`, which the
  README and documentation link to.

### Changed

- `proportional_odds` fits start at the training category frequencies: the
  score layer's weights start at zero and the cutpoints at the empirical
  cumulative logits (weighted when `sample_weight` is given), so training
  begins from the marginal distribution rather than a random score. Fitted
  models therefore differ from those of v0.2.0 with the same seed.
  `frequency_init=False` restores the previous start.
- Invalid `head_options` raise `ValueError` naming the head, rather than a
  `TypeError` from its constructor.
- Input-validation errors name the offending argument (`X_valid`, `y_train`, ...)
  and list labels that are not among `classes`. They also say what is wrong
  with a non-matrix, empty, complex, sparse, text, or non-finite `X`; sparse
  input raises `TypeError`.
- `Predictor.predict` rejects an unknown `rule` before computing predictions.
- The comparison runner exits with status 1 if any fit failed. `summary.csv`
  gains `n_failed` and `incomplete_pairs`, and a configuration whose every fit
  failed keeps a row.
- CI runs the sdist's tests against the installed wheel rather than the
  unpacked source tree.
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

[Unreleased]: https://github.com/aaronjdanielson/flexible-ordinal/compare/v0.3.1...HEAD
[0.3.1]: https://github.com/aaronjdanielson/flexible-ordinal/compare/v0.3.0...v0.3.1
[0.3.0]: https://github.com/aaronjdanielson/flexible-ordinal/releases/tag/v0.3.0
