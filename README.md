# flexible-ordinal

**Neural ordinal regression in PyTorch, with interchangeable probability heads and training losses under one training loop.**

[![CI](https://github.com/aaronjdanielson/flexible-ordinal/actions/workflows/ci.yml/badge.svg)](https://github.com/aaronjdanielson/flexible-ordinal/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/flexible-ordinal)](https://pypi.org/project/flexible-ordinal/)
[![Python versions](https://img.shields.io/pypi/pyversions/flexible-ordinal)](https://pypi.org/project/flexible-ordinal/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](https://github.com/aaronjdanielson/flexible-ordinal/blob/main/LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25245744.svg)](https://doi.org/10.5281/zenodo.25245744)

Ordered outcomes such as ratings, severity grades, and quality scores carry
information that a multiclass classifier ignores. `flexible-ordinal` fits neural
models that use the category order, and makes it straightforward to measure
whether the order helps. Eight probability heads share one feature network,
training loop, prediction interface, and set of evaluation metrics. The head
determines the probability model; the loss determines how that model is fitted;
the two are chosen independently.

- **Eight probability heads**: the three classical ordinal families (cumulative
  proportional odds, CORN-style continuation, and adjacent-category), an
  ONTRAM-style flexible cumulative model, two heads whose distributions are
  unimodal by construction (log-concave, and s-concave with a learned tail
  index), an interlacing head that, unlike continuation, does not depend on
  which end of the scale it starts from, and an unrestricted softmax control.
- **Three training losses**: categorical NLL, cumulative binary cross-entropy
  (CORAL-style), and the ranked probability score. Every head supports every
  loss, and checkpoints are always selected by validation NLL.
- **Bayesian heads.** An optional Laplace approximation gives posterior
  predictive probabilities and outcome draws conditional on the learned encoder.
- **Careful numerics**: category log probabilities are computed in log space
  without clipping, and normalization is checked rather than imposed.
- **A scikit-learn-style estimator**: `OrdinalClassifier` with `fit`,
  `predict`, `predict_proba`, and `score`, which works in pipelines and grid
  searches, chooses among heads by validation NLL, and accepts row weights.
- **Evaluation built in**: NLL, RPS, accuracy, rank MAE, and cumulative and
  class-wise reliability tables, for live models or saved predictions.
- **Benchmarks**: seven checksum-verified public datasets, a stratified splitter,
  gradient-boosting baselines, and a reproducible comparison runner.

## Installation

```bash
python -m pip install flexible-ordinal
```

The package needs Python 3.10 or later, and the core requires only NumPy and
PyTorch. `OrdinalClassifier` works with scikit-learn when it is installed but
does not need it. The gradient-boosting baselines need the optional `benchmark`
extra, which adds scikit-learn:

```bash
python -m pip install "flexible-ordinal[benchmark]"
```

Training runs on the CPU. On Linux, pip installs the CUDA build of PyTorch by
default, which is several gigabytes; to use the much smaller CPU-only build,
install PyTorch first:

```bash
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install flexible-ordinal
```

To install the development version from GitHub, use
`python -m pip install "flexible-ordinal @ git+https://github.com/aaronjdanielson/flexible-ordinal"`.
For a development install, see
[CONTRIBUTING.md](https://github.com/aaronjdanielson/flexible-ordinal/blob/main/CONTRIBUTING.md).

## Quickstart

This example generates data locally and requires no downloads.

```python
import numpy as np
from flexible_ordinal import OrdinalClassifier

rng = np.random.default_rng(7)
X = rng.normal(size=(1000, 5))
latent = 1.2 * X[:, 0] - 0.8 * X[:, 1] + 0.5 * X[:, 2] * X[:, 3] + rng.logistic(size=1000)
classes = ["poor", "fair", "good", "excellent"]                # lowest to highest
y = np.asarray(classes)[np.digitize(latent, [-1.0, 0.0, 1.0])]
X_train, X_test, y_train, y_test = X[:800], X[800:], y[:800], y[800:]

model = OrdinalClassifier(
    classes=classes,           # string labels need an order; integer labels are sorted
    head="proportional_odds",  # a list of heads, or "auto", picks by validation NLL
    hidden_dims=(32, 32),      # () gives a linear model
    epochs=1000,               # upper limit; early stopping chooses the epoch
    patience=100,
    learning_rate=1e-3,
    weight_decay=1e-4,
    optimizer="adam",          # "adamw", "sgd", "rmsprop", or a torch.optim class
)
model.fit(X_train, y_train)    # holds out 20% of the rows, stratified, to choose the epoch

model.predict(X_test)          # most probable category; rule="median" for the median
model.predict_proba(X_test)    # one column per category, in the order of model.classes_
model.score(X_test, y_test)    # mean log-likelihood per row; higher is better
print(model.best_epoch_, model.n_iter_, model.stop_reason_)
```

For three residual layers of width 64, set `hidden_dims=64, n_layers=3, residual=True`.
Shortcuts use the identity when widths match and a learned projection when they differ.
The [feature network](https://github.com/aaronjdanielson/flexible-ordinal/blob/main/docs/user-guide.md#configuring-the-feature-network)
also supports layer or batch normalization, activation choice, dropout,
learned gates for individual features, and embeddings for categorical columns.

To replace the MLP with your own PyTorch encoder, pass it to `OrdinalClassifier`.
The package infers the output width, attaches the requested head, and trains both
with the usual early stopping and validation rules.

```python
from torch import nn

encoder = nn.Sequential(nn.Linear(X_train.shape[1], 32), nn.GLU())
custom = OrdinalClassifier(classes=classes, encoder=encoder).fit(X_train, y_train)
draws = custom.sample(X_test, n_draws=100, seed=42)  # 100 labels per row
```

Each fit trains a copy of the supplied module. Access it as `custom.encoder_`.
The [custom encoder guide](https://github.com/aaronjdanielson/flexible-ordinal/blob/main/docs/user-guide.md#using-a-custom-pytorch-encoder)
also covers encoder factories and checkpoint loading.

The estimator also predicts cumulative probabilities (`predict_cdf`), expected
scores (`predict_expected`), and conditional outcome draws (`sample`), and
accepts row weights in `fit(X, y, sample_weight=w)`. It follows scikit-learn's
conventions without requiring scikit-learn, so it works in a `Pipeline` that
handles missing values or categorical columns, and in `GridSearchCV`, whose
default scoring is then the log-likelihood:

```python
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline

pipeline = make_pipeline(SimpleImputer(), OrdinalClassifier(classes=classes))
grid = {
    "ordinalclassifier__head": ["proportional_odds", "log_concave"],
    "ordinalclassifier__weight_decay": [1e-4, 1e-2],
}
search = GridSearchCV(pipeline, grid, cv=5).fit(X_train, y_train)
print(search.best_params_)
```

Probability columns follow the category order, `classes_`, while
scikit-learn's own probability scorers, such as `scoring="neg_log_loss"`,
assume sorted labels. With string labels like these, which are not in
alphabetical order, those scorers silently mismatch columns and categories.
Leave `scoring` unset, or use `ordinal_scorer("nll")` or `ordinal_scorer("rps")`,
which read `classes_`.

`fit()` is the lower-level function underneath, for an explicit validation split:

```python
from flexible_ordinal import evaluate, fit, load, save
from flexible_ordinal.datasets import stratified_split

train, valid, test = stratified_split(y, classes, seed=0)
result = fit(X[train], y[train], X[valid], y[valid], classes=classes,
             head="log_concave", epochs=1000, patience=100, seed=42)
print(evaluate(result.predictor, X[test], y[test]))       # nll, rps, accuracy, rank_mae

save(result.predictor, "artifacts/ordinal.pt")           # or save(model.predictor_, ...)
probabilities = load("artifacts/ordinal.pt").predict_proba(X[test])
```

The
[user guide](https://github.com/aaronjdanielson/flexible-ordinal/blob/main/docs/user-guide.md)
covers input requirements, every training argument, choosing a head, sample
weights, optimizers, checkpoint selection, prediction, reading the
coefficients of a linear model, and custom encoders.

## Posterior predictive draws

Set `laplace=True` to estimate uncertainty in the selected head while holding
the learned encoder fixed. For example, how many of the next 20 ratings will
be excellent?

```python
bayes = OrdinalClassifier(classes=classes, laplace=True).fit(X_train, y_train)
ratings = bayes.sample_posterior_predictive(X_test[:20], n_draws=1000, seed=7)
counts = (ratings == "excellent").sum(axis=0)
print(np.quantile(counts, [0.05, 0.5, 0.95]))
```

Each column of `ratings` uses one head draw across all 20 rows. The ordinary
`sample()` method keeps the point estimate fixed. See the
[posterior prediction guide](https://github.com/aaronjdanielson/flexible-ordinal/blob/main/docs/user-guide.md#bayesian-heads-and-posterior-prediction)
for probability draws, priors, and limits of the approximation.

## Heads and losses at a glance

Choose the probability model with `head=` and the training objective with `loss=`.

| `head=` | Probability model | Structural assumption | Related method |
| --- | --- | --- | --- |
| `proportional_odds` (default) | Logistic CDF with a shared nonlinear score and global ordered cutpoints | All cumulative logits share the same covariate effect | Proportional odds (PO) |
| `cumulative` | Transformation model with an input-dependent first threshold and positive input-dependent gaps | Cumulative probabilities cannot cross | ONTRAM ([Kook et al., 2021](https://arxiv.org/abs/2010.08376v4)) |
| `continuation` | Sequence of conditional continuation probabilities | Category probabilities follow a sequential factorization | CORN ([Shi, Cao and Raschka, 2023](https://arxiv.org/abs/2111.08851)) |
| `adjacent` | Adjacent-category logits with a shared nonlinear score | All adjacent-category log odds share the same covariate effect | Adjacent-category logit model ([Agresti, 2010](https://doi.org/10.1002/9780470594001)) |
| `log_concave` | Category log probabilities concave in the rank, with input-dependent shape | Every conditional distribution is unimodal | ORD-ACL ([Yamasaki, 2022](https://openreview.net/forum?id=1l0sClLiPc)), with softplus in place of exp; contains the binomial and Poisson heads of [Beckham and Pal (2017)](https://arxiv.org/abs/1705.05278) |
| `s_concave` | The log-concave head with one learned shape parameter γ < 0: weights (1 + γw<sub>k</sub>)<sup>1/γ</sup> for a concave w | Every conditional distribution is unimodal; tails may be heavier than log-concave | Discrete s-concavity ([Han and Wellner, 2016](https://doi.org/10.1214/15-AOS1408)) as an ordinal likelihood; nests `log_concave` as γ → 0 |
| `interlacing` | One gate per boundary in a binary search over the categories, averaged over random split orders | Category probabilities follow the averaged search; unlike `continuation`, the same model in either category order | Kerov's transition measure ([Kerov, 2003](https://doi.org/10.1090/mmono/219)) used as an ordinal likelihood |
| `softmax` | Multiclass logits normalized by softmax | No explicit ordering constraint | Multiclass control |

| `loss=` | Per-observation objective |
| --- | --- |
| `nll` (default) | −log p<sub>y</sub>(x) |
| `cumulative_bce` | Mean binary cross-entropy for the events Y ≤ k, over the K − 1 boundaries; with `proportional_odds`, a CORAL-style objective ([Cao, Mirjalili and Raschka, 2020](https://arxiv.org/abs/1901.07884)) |
| `rps` | Mean over the K − 1 boundaries of (C<sub>k</sub>(x) − 1[y ≤ k])<sup>2</sup> |

Here p<sub>k</sub>(x) = P(Y = k | x) and C<sub>k</sub>(x) = P(Y ≤ k | x) for
categories k = 1, …, K. The default model is

<p align="center">C<sub>k</sub>(x) = σ(α<sub>k</sub> − f<sub>θ</sub>(x)),&emsp;k = 1, …, K − 1,</p>

with a nonlinear score f<sub>θ</sub>, the first cutpoint anchored at
α<sub>1</sub> = 0, and positive gaps between later cutpoints. Training starts
it at the training category frequencies, with zero score weights and the
cutpoints at the empirical cumulative logits. The method names
describe related implementations, not complete reproductions of the original
papers; the differences, and a diagram of how the heads and losses fit together,
are in
[Models and training objectives](https://github.com/aaronjdanielson/flexible-ordinal/blob/main/docs/models.md).

## Evaluation and calibration

```python
from flexible_ordinal import calibration, score_predictions

log_p = model.predict_log_proba(X_test)
print(score_predictions(log_p, y_test, classes=classes))   # same keys as evaluate()
reliability = calibration(log_p, y_test, classes=classes, n_bins=10)
print(reliability["cumulative_ece"], reliability["classwise_ece"])
```

`reliability["rows"]` holds the per-bin counts, mean predictions, and observed
frequencies. See
[Evaluation and calibration](https://github.com/aaronjdanielson/flexible-ordinal/blob/main/docs/evaluation.md)
for metric definitions and guidance on interpreting reliability summaries.

## Benchmark datasets

`fetch(name)` downloads a dataset on demand, verifies its SHA-256, and caches it
at `~/.cache/flexible_ordinal` (override with `FLEXIBLE_ORDINAL_DATA`).

| Name | Rows | Features | Categories | Original labels |
| --- | ---: | ---: | ---: | --- |
| `wine_red` | 1,599 | 11 | 6 | 3–8 |
| `wine_white` | 4,898 | 11 | 7 | 3–9 |
| `era` | 1,000 | 4 | 9 | 1–9 |
| `esl` | 488 | 4 | 9 | 1–9 |
| `lev` | 1,000 | 4 | 5 | 0–4 |
| `swd` | 1,000 | 10 | 4 | 2–5 |
| `fireman` | 40,768 | 10 | 16 | 1–16 |

```python
from flexible_ordinal.datasets import fetch, stratified_split

data = fetch("esl")
train, valid, test = stratified_split(data.y, data.classes, seed=0)
```

Sources, caching, splitting rules, and the separate published Fireman partition
are described in
[Benchmark datasets](https://github.com/aaronjdanielson/flexible-ordinal/blob/main/docs/datasets.md).
Comparing heads across datasets, the `benchmarks/compare.py` runner,
category-order controls, and the gradient-boosting baselines are covered in
[Benchmarks and baselines](https://github.com/aaronjdanielson/flexible-ordinal/blob/main/docs/benchmarks.md).

## Examples

The [examples folder](https://github.com/aaronjdanielson/flexible-ordinal/blob/main/examples/README.md) has runnable scripts, ordered
from a first fit to a custom PyTorch training loop. Run them from a source
checkout after installing the package.

- [`train_demo.py`](https://github.com/aaronjdanielson/flexible-ordinal/blob/main/examples/train_demo.py)
  fits a model with explicit validation rows, evaluates it, saves and reloads
  the checkpoint, and writes the history and metrics.
- [`sklearn_pipeline.py`](https://github.com/aaronjdanielson/flexible-ordinal/blob/main/examples/sklearn_pipeline.py)
  uses a scikit-learn pipeline with imputation and one-hot encoding,
  cross-validates with `ordinal_scorer`, and grid-searches heads and network
  widths.
- [`compare_heads.py`](https://github.com/aaronjdanielson/flexible-ordinal/blob/main/examples/compare_heads.py)
  fits every head on a public benchmark and prints test scores, stop reasons,
  the selected head, and a reliability table.
- [`train_mixed.py`](https://github.com/aaronjdanielson/flexible-ordinal/blob/main/examples/train_mixed.py)
  combines numeric predictors with learned categorical embeddings and feature
  gates.
- [`train_custom.py`](https://github.com/aaronjdanielson/flexible-ordinal/blob/main/examples/train_custom.py)
  fits a custom PyTorch encoder, samples outcomes, and reloads the checkpoint.
- [`custom_loop.py`](https://github.com/aaronjdanielson/flexible-ordinal/blob/main/examples/custom_loop.py)
  trains a probability head on a convolutional network in your own PyTorch
  loop.
- [`train_bayesian.py`](https://github.com/aaronjdanielson/flexible-ordinal/blob/main/examples/train_bayesian.py)
  fits a Bayesian head and samples from its posterior predictive distribution.

[`benchmarks/compare.py`](https://github.com/aaronjdanielson/flexible-ordinal/blob/main/benchmarks/compare.py)
runs the paired benchmark comparison from a source checkout, and
[`benchmarks/simulate.py`](https://github.com/aaronjdanielson/flexible-ordinal/blob/main/benchmarks/simulate.py)
scores the heads against known category probabilities.

## Documentation

- [User guide](https://github.com/aaronjdanielson/flexible-ordinal/blob/main/docs/user-guide.md):
  the estimator and `fit()`, inputs, choosing a head, sample weights, optimizers,
  prediction, linear-model coefficients, saving and loading, custom training loops
- [Models and training objectives](https://github.com/aaronjdanielson/flexible-ordinal/blob/main/docs/models.md):
  parameterizations, identification, and relation to published methods
- [Evaluation and calibration](https://github.com/aaronjdanielson/flexible-ordinal/blob/main/docs/evaluation.md)
- [Benchmark datasets](https://github.com/aaronjdanielson/flexible-ordinal/blob/main/docs/datasets.md)
- [Benchmarks and baselines](https://github.com/aaronjdanielson/flexible-ordinal/blob/main/docs/benchmarks.md)
- Methods note: probability models, objectives, identification, numerical
  evaluation, and references
  ([PDF](https://github.com/aaronjdanielson/flexible-ordinal/blob/main/docs/ordinal_methods.pdf),
  [LaTeX](https://github.com/aaronjdanielson/flexible-ordinal/blob/main/docs/ordinal_methods.tex))
- Results report: experimental protocol, benchmark measurements, and limits on
  their interpretation. Historical: it covers proportional odds, cumulative,
  continuation, and softmax, and predates the adjacent, log-concave, s-concave,
  and interlacing heads; the
  [orientation run](https://github.com/aaronjdanielson/flexible-ordinal/blob/main/docs/benchmarks.md#orientation-run-of-the-neural-heads)
  covers those
  ([PDF](https://github.com/aaronjdanielson/flexible-ordinal/blob/main/docs/ordinal_results.pdf),
  [LaTeX](https://github.com/aaronjdanielson/flexible-ordinal/blob/main/docs/ordinal_results.tex))

## Status and scope

- **Alpha.** The API may change between 0.x releases; changes are recorded in
  the [changelog](https://github.com/aaronjdanielson/flexible-ordinal/blob/main/CHANGELOG.md).
- **CPU training.** The high-level training API runs on CPU, and predictions are
  returned as NumPy arrays.
- **Feature encoders.** The built-in MLP and custom modules receive dense 2D
  batches. For other input formats, use the [PyTorch heads and losses directly](https://github.com/aaronjdanielson/flexible-ordinal/blob/main/docs/user-guide.md#custom-training-loops-and-encoders).
- **Uncertainty.** The optional [Laplace approximation](https://github.com/aaronjdanielson/flexible-ordinal/blob/main/docs/models.md#bayesian-heads)
  covers head parameters only. It conditions on the selected architecture,
  encoder and preprocessing. Multiple-imputation inference is outside its scope.

## Roadmap

- Additional heads that test specific structural assumptions: location–scale and
  ordered probit. (A binomial head needs no separate implementation: it is the
  special case of `log_concave` whose decrements are fixed and do not depend on
  the input.)
- Conformal prediction sets: contiguous ranges of categories with a
  finite-sample coverage guarantee, computed from any head's probabilities.
- A full report of the known-probability simulation in `benchmarks/simulate.py`,
  with paired category-order controls, alongside the real-data benchmark.
- Re-running the reported benchmark against a tagged release, so every reported
  number is traceable to a source revision.
- Support for user-supplied split files in the comparison runner, for grouped or
  temporal data.

## Citation

If you use this software, please cite it. GitHub's "Cite this repository" button
provides formatted citations from
[CITATION.cff](https://github.com/aaronjdanielson/flexible-ordinal/blob/main/CITATION.cff).
Each release is archived on Zenodo. The DOI [10.5281/zenodo.25245744](https://doi.org/10.5281/zenodo.25245744)
resolves to the latest release, and the Zenodo page lists the DOI of each version.

```bibtex
@software{danielson_flexible_ordinal,
  author  = {Danielson, Aaron},
  title   = {flexible-ordinal: Neural ordinal regression with interchangeable probability heads and losses},
  year    = {2026},
  version = {0.3.1},
  doi     = {10.5281/zenodo.25245744},
  url     = {https://github.com/aaronjdanielson/flexible-ordinal}
}
```

Please also cite the original methods you use: CORAL
([Cao, Mirjalili and Raschka, 2020](https://arxiv.org/abs/1901.07884)), CORN
([Shi, Cao and Raschka, 2023](https://arxiv.org/abs/2111.08851)), and ONTRAM
([Kook, Herzog, Hothorn, Dürr and Sick, 2021](https://arxiv.org/abs/2010.08376v4)).

## Contributing

Bug reports and pull requests are welcome. See
[CONTRIBUTING.md](https://github.com/aaronjdanielson/flexible-ordinal/blob/main/CONTRIBUTING.md)
for the development setup, tests, and conventions.

## License

MIT. See [LICENSE](https://github.com/aaronjdanielson/flexible-ordinal/blob/main/LICENSE).
