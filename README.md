# flexible-ordinal

**Neural ordinal regression in PyTorch, with interchangeable probability heads and training losses under one training loop.**

[![CI](https://github.com/aaronjdanielson/flexible-ordinal/actions/workflows/ci.yml/badge.svg)](https://github.com/aaronjdanielson/flexible-ordinal/actions/workflows/ci.yml)
[![Python 3.10–3.14](https://img.shields.io/badge/python-3.10%E2%80%933.14-blue)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

Ordered outcomes such as ratings, severity grades, and quality scores carry
information that a multiclass classifier ignores. `flexible-ordinal` fits neural
models that use the category order, and makes it straightforward to measure
whether the order helps. Seven probability heads share one feature network,
training loop, prediction interface, and set of evaluation metrics. The head
determines the probability model; the loss determines how that model is fitted;
the two are chosen independently.

- **Seven probability heads**: the three classical ordinal families (cumulative
  proportional odds, CORN-style continuation, and adjacent-category), an
  ONTRAM-style flexible cumulative model, two heads whose distributions are
  unimodal by construction (log-concave, and s-concave with a learned tail
  index), and an unrestricted softmax control.
- **Three training losses**: categorical NLL, cumulative binary cross-entropy
  (CORAL-style), and the ranked probability score. Every head supports every
  loss, and checkpoints are always selected by validation NLL.
- **Careful numerics**: category log probabilities are computed in log space
  without clipping, and normalization is checked rather than imposed.
- **Evaluation built in**: NLL, RPS, accuracy, rank MAE, and cumulative and
  class-wise reliability tables, for live models or saved predictions.
- **Benchmarks**: seven checksum-verified public datasets, a stratified splitter,
  gradient-boosting baselines, and a reproducible comparison runner.

```mermaid
flowchart LR
    X["Numeric features"] --> S["Standardize<br/>(training-row statistics)"]
    S --> F["Shared MLP<br/>hidden_dims"]
    F --> PO["proportional_odds"]
    F --> CU["cumulative"]
    F --> CO["continuation"]
    F --> AD["adjacent"]
    F --> LC["log_concave"]
    F --> SC["s_concave"]
    F --> SM["softmax"]
    PO --> P["Category log probabilities<br/>(n × K)"]
    CU --> P
    CO --> P
    AD --> P
    LC --> P
    SC --> P
    SM --> P
    P --> L1["loss: nll"]
    P --> L2["loss: cumulative_bce"]
    P --> L3["loss: rps"]
```

## Installation

The package is not yet on PyPI. Install it from GitHub (Python 3.10 or later):

```bash
python -m pip install "flexible-ordinal @ git+https://github.com/aaronjdanielson/flexible-ordinal"
```

The core requires only NumPy and PyTorch. The gradient-boosting baselines need
the optional `benchmark` extra, which adds scikit-learn:

```bash
python -m pip install "flexible-ordinal[benchmark] @ git+https://github.com/aaronjdanielson/flexible-ordinal"
```

To pin a specific release or commit, append `@<tag-or-commit>` to the URL. A
consuming project can record the same requirement string in its own
`pyproject.toml`. For a development install, see [CONTRIBUTING.md](CONTRIBUTING.md).

## Quickstart

This example generates data locally and requires no downloads.

```python
import numpy as np
from flexible_ordinal import evaluate, fit, load, save
from flexible_ordinal.datasets import stratified_split

rng = np.random.default_rng(7)
X = rng.normal(size=(600, 5))
latent = 1.2 * X[:, 0] - 0.8 * X[:, 1] + 0.5 * X[:, 2] * X[:, 3] + rng.logistic(size=600)
classes = ("poor", "fair", "good", "excellent")            # lowest to highest
y = np.asarray(classes)[np.digitize(latent, [-1.0, 0.0, 1.0])]
train, valid, test = stratified_split(y, classes, seed=0)

result = fit(X[train], y[train], X[valid], y[valid], classes=classes,
             head="proportional_odds", loss="nll", epochs=1000, patience=100, seed=42)
print(evaluate(result.predictor, X[test], y[test]))         # nll, rps, accuracy, rank_mae
print(result.best_epoch, result.epochs_run, result.stop_reason)

save(result.predictor, "artifacts/ordinal.pt")
probabilities = load("artifacts/ordinal.pt").predict_proba(X[test])  # columns follow classes
```

Predictors also return cumulative probabilities, mode or median labels, and
conditional outcome draws. The [user guide](docs/user-guide.md) covers input
requirements, every `fit()` argument, checkpoint selection, and prediction.

## Heads and losses at a glance

Choose the probability model with `head=` and the training objective with `loss=`.

| `head=` | Probability model | Structural assumption | Related method |
| --- | --- | --- | --- |
| `proportional_odds` (default) | Logistic CDF with a shared nonlinear score and global ordered cutpoints | All cumulative logits share the same covariate effect | Proportional odds (PO) |
| `cumulative` | Transformation model with an input-dependent first threshold and positive input-dependent gaps | Cumulative probabilities cannot cross | ONTRAM ([Kook et al., 2021](https://arxiv.org/abs/2010.08376v4)) |
| `continuation` | Sequence of conditional continuation probabilities | Category probabilities follow a sequential factorization | CORN ([Shi, Cao and Raschka, 2023](https://arxiv.org/abs/2111.08851)) |
| `adjacent` | Adjacent-category logits with a shared nonlinear score | All adjacent-category log odds share the same covariate effect | Adjacent-category logit model ([Agresti, 2010](https://doi.org/10.1002/9780470594001)) |
| `log_concave` | Category log probabilities concave in the rank, with input-dependent shape | Every conditional distribution is unimodal | ORD-ACL ([Yamasaki, 2022](https://openreview.net/forum?id=1l0sClLiPc)), with softplus in place of exp; contains the binomial and Poisson heads of [Beckham and Pal (2017)](https://arxiv.org/abs/1705.05278) |
| `s_concave` | The log-concave head with one learned tail index $\gamma<0$: weights $(1+\gamma w_k)^{1/\gamma}$ for a concave $w$ | Every conditional distribution is unimodal; tails may be heavier than log-concave | Discrete s-concavity ([Han and Wellner, 2016](https://doi.org/10.1214/15-AOS1408)) as an ordinal likelihood; nests `log_concave` as $\gamma\to 0$ |
| `softmax` | Multiclass logits normalized by softmax | No explicit ordering constraint | Multiclass control |

| `loss=` | Per-observation objective |
| --- | --- |
| `nll` (default) | $-\log p_y(x)$ |
| `cumulative_bce` | Mean binary cross-entropy for the events $Y\leq k$, over the $K-1$ boundaries; with `proportional_odds`, a CORAL-style objective ([Cao, Mirjalili and Raschka, 2020](https://arxiv.org/abs/1901.07884)) |
| `rps` | $\frac{1}{K-1}\sum_{k=1}^{K-1}\left(C_k(x)-\mathbf{1}[y\leq k]\right)^2$ |

Here $p_k(x)=P(Y=k\mid x)$ and $C_k(x)=P(Y\leq k\mid x)$ for categories
$k=1,\ldots,K$. The default model is

$$
C_k(x)=\sigma\left(\alpha_k-f_\theta(x)\right),\qquad k=1,\ldots,K-1,
$$

with a nonlinear score $f_\theta$, the first cutpoint anchored at $\alpha_1=0$,
and positive gaps between later cutpoints. The method names describe related
implementations, not complete reproductions of the original papers; the
differences are listed in [Models and training objectives](docs/models.md).

## Evaluation and calibration

```python
from flexible_ordinal import calibration, score_predictions

log_p = result.predictor.predict_log_proba(X[test])
print(score_predictions(log_p, y[test], classes=classes))  # same keys as evaluate()
reliability = calibration(log_p, y[test], classes=classes, n_bins=10)
print(reliability["cumulative_ece"], reliability["classwise_ece"])
```

`reliability["rows"]` holds the per-bin counts, mean predictions, and observed
frequencies. See [Evaluation and calibration](docs/evaluation.md) for metric
definitions and guidance on interpreting reliability summaries.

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
are described in [Benchmark datasets](docs/datasets.md). Comparing heads across
datasets, the `benchmarks/compare.py` runner, category-order controls, and the
gradient-boosting baselines are covered in
[Benchmarks and baselines](docs/benchmarks.md).

## Examples

- [`examples/train_demo.py`](examples/train_demo.py) fits a model to simulated
  data, evaluates it, saves and reloads the checkpoint, and writes the history
  and metrics:

  ```bash
  python examples/train_demo.py --output artifacts/demo
  ```

- [`benchmarks/compare.py`](benchmarks/compare.py) runs the paired benchmark
  comparison from a source checkout.

## Documentation

- [User guide](docs/user-guide.md): inputs, training, checkpoint selection,
  prediction, saving and loading, custom training loops
- [Models and training objectives](docs/models.md): parameterizations,
  identification, and relation to published methods
- [Evaluation and calibration](docs/evaluation.md)
- [Benchmark datasets](docs/datasets.md)
- [Benchmarks and baselines](docs/benchmarks.md)
- Methods note: probability models, objectives, identification, numerical
  evaluation, and references
  ([PDF](https://github.com/aaronjdanielson/flexible-ordinal/releases/latest/download/ordinal_methods.pdf),
  [LaTeX](docs/ordinal_methods.tex))
- Results report: experimental protocol, benchmark measurements, and limits on
  their interpretation
  ([PDF](https://github.com/aaronjdanielson/flexible-ordinal/releases/latest/download/ordinal_results.pdf),
  [LaTeX](docs/ordinal_results.tex))

## Status and scope

- **Alpha.** The API may change between 0.x releases; changes are recorded in
  [CHANGELOG.md](CHANGELOG.md).
- **CPU training.** The high-level training API runs on CPU, and predictions are
  returned as NumPy arrays.
- **Point estimation.** Parameters are estimated by optimization. `sample()` draws
  outcomes at the fitted parameters; Bayesian posterior sampling and
  multiple-imputation inference are outside the current implementation.
- **Not yet on PyPI.** Install from GitHub as shown above.

## Roadmap

- Additional heads that test specific structural assumptions: location–scale and
  ordered probit. (A binomial head needs no separate implementation: it is the
  special case of `log_concave` whose decrements are fixed and do not depend on
  the input.)
- Conformal prediction sets: contiguous ranges of categories with a
  finite-sample coverage guarantee, computed from any head's probabilities.
- A known-probability simulation study with paired category-order controls,
  alongside the real-data benchmark.
- Re-running the reported benchmark against a tagged release, so every reported
  number is traceable to a source revision.
- Leakage-free preprocessing helpers for missing values and categorical
  predictors, and a loader for user-supplied data.
- Support for user-supplied split files in the comparison runner, for grouped or
  temporal data.

## Citation

If you use this software, please cite it. GitHub's "Cite this repository" button
provides formatted citations from [CITATION.cff](CITATION.cff).

```bibtex
@software{danielson_flexible_ordinal,
  author  = {Danielson, Aaron},
  title   = {flexible-ordinal: Neural ordinal regression with interchangeable probability heads and losses},
  year    = {2026},
  version = {0.2.0},
  url     = {https://github.com/aaronjdanielson/flexible-ordinal}
}
```

Please also cite the original methods you use: CORAL
([Cao, Mirjalili and Raschka, 2020](https://arxiv.org/abs/1901.07884)), CORN
([Shi, Cao and Raschka, 2023](https://arxiv.org/abs/2111.08851)), and ONTRAM
([Kook, Herzog, Hothorn, Dürr and Sick, 2021](https://arxiv.org/abs/2010.08376v4)).

## Contributing

Bug reports and pull requests are welcome. See [CONTRIBUTING.md](CONTRIBUTING.md)
for the development setup, tests, and conventions.

## License

MIT. See [LICENSE](LICENSE).
