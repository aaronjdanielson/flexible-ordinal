# Flexible Ordinal Regression

A small PyTorch package for comparing neural probability models for ordered
outcomes. Four heads share one feature network, training loop, prediction
interface, and set of evaluation metrics. The head determines the probability
model; the loss determines how that model is fitted.

The package currently estimates model parameters by optimization. It supports
conditional outcome sampling at those fitted parameters; Bayesian posterior
sampling and multiple-imputation inference are outside the current implementation.

## Installation

For development, from a source checkout:

~~~bash
python -m pip install -e .
~~~

To use the package from another project, install it as a dependency rather than
copying files. Any of these work, and none requires this repository to be present
afterwards:

~~~bash
python -m pip install /path/to/flexible-ordinal          # from a source directory
python -m pip install dist/flexible_ordinal-0.2.0-py3-none-any.whl
python -m pip install dist/flexible_ordinal-0.2.0.tar.gz
~~~

Build those distributions with `python -m build`. Once the project has a git
remote, `python -m pip install git+<url>` works as well, and the consuming
project can pin it in its own `pyproject.toml` dependency list.

The neural package requires NumPy and PyTorch. Dataset downloads use Python's
standard-library HTTP tools; parsing, splitting, and evaluation also use NumPy.
The gradient-boosting module is an optional extra that pulls in scikit-learn:

~~~bash
python -m pip install -e '.[benchmark]'
~~~

Prefer the extra over installing scikit-learn separately, so the requirement is
recorded rather than assumed. Importing `flexible_ordinal.gbm` without it raises
a message naming the extra. Nothing in the core imports scikit-learn.

The installable package is the library only. `benchmarks/compare.py` is
experiment orchestration and is deliberately not packaged; it ships in the source
distribution so the test suite runs from an unpacked sdist.

The high-level training API runs on CPU. Predictions are returned as NumPy arrays.

## Models and training objectives

Use the following names in the `head` argument to `fit()`.

| Head | Probability model | Structural assumption |
| --- | --- | --- |
| `proportional_odds` | Logistic CDF with a shared nonlinear score and global ordered cutpoints | All cumulative logits share the same covariate effect |
| `cumulative` | ONTRAM-style transformation with an input-dependent first threshold and positive input-dependent gaps | Cumulative probabilities cannot cross |
| `continuation` | CORN-style sequence of conditional continuation probabilities | Category probabilities follow a sequential factorization |
| `softmax` | Multiclass logits normalized by softmax | No explicit ordering constraint |

Let the mathematical category ranks be $Y\in\{1,\ldots,K\}$, with

$$
p_k(x)=P(Y=k\mid x),\qquad C_k(x)=\sum_{j=1}^{k}p_j(x).
$$

Each head returns $\log p_k(x)$. The default proportional-odds model uses

$$
C_k(x)=\sigma\!\left(\alpha_k-f_\theta(x)\right),
\qquad k=1,\ldots,K-1.
$$

The first finite cutpoint is anchored at $\alpha_1=0$; later gaps are positive.
The logistic scale is fixed. These constraints identify the latent location and
scale. A nonlinear $f_\theta$ still imposes proportional odds.

All four heads support all three `loss` values:

| Loss | Per-observation objective |
| --- | --- |
| `nll` | $-\log p_y(x)$ |
| `cumulative_bce` | Mean binary cross-entropy for the events $Y\leq k$, over the $K-1$ boundaries |
| `rps` | $\frac{1}{K-1}\sum_{k=1}^{K-1}[C_k(x)-\mathbf{1}\{y\leq k\}]^2$ |

The training objective is averaged over observations. **Checkpoint selection
always uses validation NLL**, including when training uses cumulative BCE or RPS.

The method names describe related implementations, not complete reproductions
of the original papers. The cumulative head uses softplus gaps in place of
ONTRAM's exponential gaps. Continuation/NLL uses CORN's conditional likelihood
numerator but normalizes by observations rather than eligible binary tasks.
Proportional odds with cumulative BCE is a CORAL-style objective with ordered
cutpoints enforced throughout training and a mean over boundaries.

See [the methods note](docs/ordinal_methods.tex) for the exact parameterizations,
identification constraints, loss normalizations, and numerical formulas.

## Training and prediction

This example generates data locally and requires no downloads.

~~~python
import numpy as np

from flexible_ordinal import evaluate, fit, load, save
from flexible_ordinal.datasets import stratified_split

rng = np.random.default_rng(7)
X = rng.normal(size=(600, 5))
latent = (
    1.2 * X[:, 0] - 0.8 * X[:, 1]
    + 0.5 * X[:, 2] * X[:, 3] + rng.logistic(size=len(X))
)
classes = ("poor", "fair", "good", "excellent")
y = np.asarray(classes)[np.digitize(latent, [-1.0, 0.0, 1.0])]
train, valid, test = stratified_split(y, classes, seed=0)

epoch_cap = 1000
result = fit(
    X[train], y[train], X[valid], y[valid],
    classes=classes,
    head="proportional_odds",
    loss="nll",
    hidden_dims=(32, 32),
    epochs=epoch_cap,
    patience=100,
    seed=42,
)

predictor = result.predictor
print(evaluate(predictor, X[test], y[test]))
print({
    "best_epoch": result.best_epoch,
    "epochs_run": len(result.history),
    "reached_epoch_cap": len(result.history) == epoch_cap,
})

save(predictor, "artifacts/ordinal.pt")
restored = load("artifacts/ordinal.pt")
probabilities = restored.predict_proba(X[test])
~~~

The epoch budget above is for this example. Select budgets and stopping rules
using training and validation information for a substantive comparison.

### Input requirements and preprocessing

- `X` must be a nonempty, finite numeric matrix. Every split must use the same
  features in the same column order.
- `classes` explicitly lists labels from lowest to highest. Labels may be strings
  or integers; their numerical spacing is not used.
- Every declared category must appear in the training data. Validation and test
  data may contain a subset of the declared categories.
- Fit imputation and categorical encoding on training rows, then apply the fitted
  transformations to validation, test, and future rows. The core API does not
  accept missing predictors or string-valued predictor columns.
- `fit()` learns means and population standard deviations from training rows
  only. Constant columns receive scale one. Set `standardize=False` if an external
  pipeline already performs scaling; do not add an intercept column.

For grouped or temporal observations, construct suitable partitions before
calling `fit()`. The provided stratified splitter is intended for ungrouped
observations.

### Training history and checkpoint selection

`fit()` returns a `FitResult` with `predictor`, `history`, `best_epoch`, `head`,
and `loss`. Each history record contains `epoch`, `train_objective`, `train_nll`,
`valid_nll`, and `valid_rps`.

Early stopping counts epochs without an improvement greater than `min_delta`.
The returned checkpoint has the smallest recorded validation NLL, including
smaller improvements that do not reset the patience counter. `best_epoch` is
therefore distinct from the number of epochs actually executed.

Record both quantities and the epoch cap. A run with
`len(result.history) == epoch_cap` reached the cap and needs its stopping history
reviewed; this simple check does not distinguish an early-stopping event that
coincides with the final allowed epoch. The current `FitResult` has no separate
stopping-reason field.

An early-stopping event is a model-selection decision, not a proof of optimizer
convergence. These fits are not MCMC chains and have no burn-in period.
`hidden_dims=()` gives a linear feature-to-head model.

The optimizer is Adam. Weight decay applies to the network parameters, excluding
the proportional-odds head's global raw-gap parameters. The cumulative head's
gap-generating network weights are penalized. Equal numerical weight decay
therefore need not induce equivalent regularization across heads or loss scales.

### Prediction methods

All probability columns follow `predictor.classes`.

| Method | Output |
| --- | --- |
| `predict_log_proba(X)` | Category log probabilities, shape `(n, K)` |
| `predict_proba(X)` | Category probabilities, shape `(n, K)` |
| `predict_cdf(X)` | $P(Y\leq k\mid X)$ for the first $K-1$ ranks, shape `(n, K-1)` |
| `predict(X, rule="mode")` | Labels chosen to minimize conditional 0–1 loss |
| `predict(X, rule="median")` | Labels chosen to minimize conditional absolute rank loss |
| `sample(X, n_draws=10, seed=7)` | Conditional outcome draws, shape `(n, 10)` |

Save/load preserves the network architecture, head, weights, parameter dtype,
feature scaling, and class order. Checkpoints support prediction; they do not
store optimizer state for resuming training. Feature names and external
preprocessing objects remain the caller's responsibility.

## Evaluation and calibration

`evaluate(predictor, X_test, y_test)` returns:

| Key | Definition |
| --- | --- |
| `nll` | Mean negative log probability of the observed category, in nats |
| `rps` | Mean squared cumulative error, normalized by $K-1$ |
| `accuracy` | Fraction correct under the mode decision rule |
| `rank_mae` | Mean absolute difference between true and predicted category ranks, using the median rule |

NLL, RPS, and rank MAE are minimized; accuracy is maximized. Rank MAE uses class
positions, so labels such as `(2, 5, 20)` have consecutive ranks.

Calibration and rescoring of saved predictions are already implemented:

~~~python
from flexible_ordinal.evaluate import calibration, score_predictions

log_p = predictor.predict_log_proba(X[test])
metrics = score_predictions(log_p, y[test], classes=classes)
reliability = calibration(log_p, y[test], classes=classes, n_bins=10)

print(reliability["cumulative_ece"])
print(reliability["classwise_ece"])
# reliability["rows"] contains bin counts, mean predictions, and event frequencies.
~~~

The reliability summaries use equal-width bins and omit empty bins. They depend
on sample size, binning, and the distribution of predictions. A positive empirical
ECE can arise under correct probabilities; there is no universal numerical
calibration threshold. A simulation reference based on resampling labels from
the fitted probabilities requires uncertainty intervals, not just its mean.
Cumulative and classwise reliability should be examined separately.

## Benchmark datasets

`fetch()` downloads a dataset on demand, verifies its recorded SHA-256, and
checks its parsed shape and label set. Files are cached at
`~/.cache/flexible_ordinal`; set `FLEXIBLE_ORDINAL_DATA` to use another directory.

| Name | Rows | Features | Classes | Original labels |
| --- | ---: | ---: | ---: | --- |
| `wine_red` | 1,599 | 11 | 6 | 3–8 |
| `wine_white` | 4,898 | 11 | 7 | 3–9 |
| `era` | 1,000 | 4 | 9 | 1–9 |
| `esl` | 488 | 4 | 9 | 1–9 |
| `lev` | 1,000 | 4 | 5 | 0–4 |
| `swd` | 1,000 | 10 | 4 | 2–5 |
| `fireman` | 40,768 | 10 | 16 | 1–16 |

The wine data come from UCI; ERA, ESL, LEV, and SWD use the recorded OpenML files;
Fireman uses the CORN repository. `list_datasets()` lists supported names and
`describe(name)` returns the download specification.

`stratified_split(y, classes, seed=0)` returns row indices with default proportions
60%/20%/20%. Integer rounding and training coverage of rare categories take
precedence over exact proportions. A rare category may be absent from a held-out
split.

`fetch_fireman_balanced()` provides a separate, published partition with
30,922 training, 1,628 validation, and 8,138 test rows. Its labels are 0–15,
unlike the full Fireman file's 1–16. Keep this benchmark distinct from a new split
of the full dataset.

## Comparing heads on a dataset

This loop uses one split, class order, and training configuration for all four
neural heads. It calls the public API directly.

~~~python
from flexible_ordinal import evaluate, fit
from flexible_ordinal.datasets import fetch, stratified_split

data = fetch("esl")
train, valid, test = stratified_split(data.y, data.classes, seed=0)
epoch_cap = 4000

for head in ("proportional_odds", "cumulative", "continuation", "softmax"):
    result = fit(
        data.X[train], data.y[train], data.X[valid], data.y[valid],
        classes=data.classes,
        head=head,
        loss="nll",
        epochs=epoch_cap,
        patience=100,
        seed=0,
    )
    print(
        head,
        evaluate(result.predictor, data.X[test], data.y[test]),
        {
            "best_epoch": result.best_epoch,
            "epochs_run": len(result.history),
            "reached_epoch_cap": len(result.history) == epoch_cap,
        },
    )
~~~

This is a single-split demonstration, not a tuned benchmark. Repeat the same
procedure over `list_datasets()` and predeclared seeds for a suite. For a research
comparison, record the realized splits, configuration, preprocessing, history,
budget status, predictions, and software versions. Varying optimization seeds on
one split does not measure uncertainty from sampling new datasets.

The repository experiment entry point is `benchmarks/compare.py`. Inspect its
available arguments in the source checkout:

~~~bash
python benchmarks/compare.py --help
python benchmarks/compare.py --datasets esl --seeds 0 1 2 --output results/esl
~~~

Runner-specific artifacts and options should be checked against the runner
version being used; the public-API example above does not depend on that script.

For category-order controls, fix permutations before fitting, refit under each
order, and restore probability columns to the natural order before scoring.
Average permutations within each seed. The permutation penalty measures
sensitivity to the supplied order; the difference from the multiclass baseline
measures predictive benefit. These are different comparisons. Reversal preserves
adjacency but is not an exact implementation-level symmetry of every ordinal head.

### Gradient-boosting comparisons

`gbm.py` supplies `fit_multiclass_gbm()` and `fit_ordinal_gbm()`, based on
scikit-learn's histogram gradient boosting. The latter fits Frank–Hall binary
threshold models and repairs crossing survival probabilities by a running minimum.
Repair yields a valid distribution but can assign zero probability to an observed
category, giving infinite test NLL. Optional uniform mixing changes the evaluated
model and must be recorded.

These are currently benchmark helpers: they accept `X_test` during fitting and
return stored predictions for those rows. Their `predict_log_proba()` does not
evaluate new inputs, and the neural save/load API does not serialize fitted GBM
estimators. Frank–Hall selects each binary model by its own validation binary
log loss, rather than selecting the final distribution by categorical NLL.

## Package organization

| Module | Responsibility |
| --- | --- |
| `model.py` | Shared feature network, scaling buffers, and selected head |
| `heads.py` | Four probability parameterizations and normalization checks |
| `losses.py` | NLL, cumulative BCE, and normalized RPS |
| `data.py` | Numeric input validation and explicit label-to-rank mapping |
| `train.py` | Minibatch optimization, validation history, checkpoint selection |
| `predict.py` | Probability predictions, decision rules, conditional sampling |
| `evaluate.py` | Predictive scores, saved-prediction scoring, reliability bins |
| `io.py` | Prediction checkpoint serialization |
| `datasets.py` | Dataset specifications, downloads, verification, splitting |
| `gbm.py` | Optional gradient-boosting comparison helpers |

Package modules live in `src/flexible_ordinal/`. `OrdinalModel` is a standard
`torch.nn.Module` returning category log probabilities. In a custom training
loop, categorical NLL is `torch.nn.functional.nll_loss(model(X), y_ranks)`,
with integer targets indexed from zero.

## Documentation and verification

- [Methods](docs/ordinal_methods.tex): probability models, objectives,
  identification, numerical evaluation, and references.
- [Results](docs/ordinal_results.tex): experimental protocol, reported benchmark
  measurements, and limits on their interpretation.

Run the repository tests with pytest installed:

~~~bash
python -m pytest -q
~~~

Compile the results report from the repository root with a LaTeX installation:

~~~bash
mkdir -p output/pdf
pdflatex -halt-on-error -interaction=nonstopmode -output-directory=output/pdf docs/ordinal_results.tex
pdflatex -halt-on-error -interaction=nonstopmode -output-directory=output/pdf docs/ordinal_results.tex
~~~

## License

MIT. See [LICENSE](LICENSE).
