# Benchmarks and baselines

[← README](../README.md) · [Documentation index](README.md)

The reported benchmark results, with their experimental protocol and limits on
interpretation, are in the results report
([PDF](https://github.com/aaronjdanielson/flexible-ordinal/releases/latest/download/ordinal_results.pdf),
[LaTeX source](ordinal_results.tex)). That comparison is historical: it covers
four neural heads (proportional odds, cumulative, continuation, and softmax)
and the gradient-boosting baselines, and predates the adjacent, log-concave,
s-concave, and interlacing heads.

## Comparing heads on one dataset

This loop uses one split, category order, and training configuration for every
neural head. It calls the public API directly.

```python
from flexible_ordinal import HEADS, evaluate, fit
from flexible_ordinal.datasets import fetch, stratified_split

data = fetch("esl")
train, valid, test = stratified_split(data.y, data.classes, seed=0)

for head in sorted(HEADS):
    result = fit(
        data.X[train], data.y[train], data.X[valid], data.y[valid],
        classes=data.classes,
        head=head,
        loss="nll",
        epochs=4000,
        patience=100,
        seed=0,
    )
    print(
        head,
        evaluate(result.predictor, data.X[test], data.y[test]),
        {
            "best_epoch": result.best_epoch,
            "epochs_run": result.epochs_run,
            "stop_reason": result.stop_reason,
        },
    )
```

This is a single-split demonstration, not a tuned benchmark. Repeat the same
procedure over `list_datasets()` and predeclared seeds for a suite. For a research
comparison, record the realized splits, configuration, preprocessing, history,
budget status, predictions, and software versions. Varying optimization seeds on
one split does not measure uncertainty from sampling new datasets.

## The comparison runner

`benchmarks/compare.py` is the repository's experiment entry point. It is
experiment orchestration rather than library code, so it is not installed with
the package; run it from a source checkout with the `benchmark` extra installed.

```bash
python benchmarks/compare.py --help
python benchmarks/compare.py --datasets esl --seeds 0 1 2 --output results/esl
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--datasets` | all | Dataset names from `list_datasets()` |
| `--seeds` | `0 1 2` | Initialization seeds |
| `--split-seed` | `0` | Seed for `stratified_split` and the order permutations |
| `--permutations` | `0` | Number of order-destroying permutations in addition to the natural order |
| `--fractions` | `1.0` | Nested training-set fractions, for learning curves |
| `--models` | all | Subset of configurations as `head/loss`, e.g. `proportional_odds/nll` |
| `--output` | `artifacts/comparison` | Output directory; existing dataset directories are never overwritten |

The runner fits ten neural configurations (proportional odds with each of the
three losses; softmax, continuation, cumulative, adjacent, log-concave,
s-concave, and interlacing with NLL) and two gradient-boosting baselines. The
adjacent, log-concave, s-concave, and interlacing heads were added after the
reported benchmark and are not in its tables. Every configuration on a given dataset and split
seed sees identical training, validation, and test rows. Epoch budgets are set
per dataset, and a fit that ends on the epoch cap rather than by early stopping
is flagged as budget-limited: comparing it against a converged fit measures the
budget, not the model.

For each fit it writes the realized row indices, test log probabilities (in the
original category order), the epoch history, calibration bins, a run record with
library versions, and, for neural heads, the model checkpoint. It also writes
`records.json` and an aggregated `summary.csv`. Failed fits are recorded rather
than dropped: `summary.csv` counts them in `n_failed`, and sets
`incomplete_pairs` on every row of a dataset, fraction, and order kind in which
some configuration lacks a result that another has, so those rows are not a
paired comparison. After writing everything, the runner exits with status 1 if
any fit failed. For boosting, `best_epoch` and `epochs_run` hold the selected
and the largest evaluated ensemble size, and `budget_limited` means the search
reached `max_iter` without a patience stop. Check runner-specific artifacts and
options against the version of the runner being used.

## Category-order controls

To measure how much a model relies on the supplied order, fix permutations of the
category order before fitting, refit under each order, and restore probability
columns to the natural order before scoring. Average permutations within each
seed.

- The **permutation penalty** measures sensitivity to the supplied order.
- The **difference from the multiclass baseline** measures predictive benefit.

These are different comparisons: sensitivity to category order does not by itself
establish a predictive advantage. The runner excludes the identity and the
reversal from its permutations, because reversal preserves adjacency. Reversal
is nevertheless not an exact implementation-level symmetry of every ordinal head.

## Gradient-boosting baselines

`flexible_ordinal.gbm` requires the optional `benchmark` extra (scikit-learn):

```bash
python -m pip install "flexible-ordinal[benchmark]"
```

Importing it without scikit-learn raises an error naming the extra. Nothing in
the core package imports scikit-learn.

It supplies two helpers built on scikit-learn's histogram gradient boosting:

- `fit_multiclass_gbm()`: an unrestricted multiclass model, the strong tabular
  control.
- `fit_ordinal_gbm()`: Frank–Hall binary threshold models for the events $Y>k$,
  differenced into category probabilities.

Both take `X_train, y_train, X_valid, y_valid`, an optional `X_test`, and
`classes=`, and apply the same label checks as `fit()`. They select the number of
boosting iterations with the caller's validation rows rather than an internal
resample, so the protocol matches the neural runs; the ensemble is evaluated
every 25 iterations up to `max_iter`, stopping after `patience` evaluations
without improvement. Extra keyword arguments go to scikit-learn's
`HistGradientBoostingClassifier`.

```python
from flexible_ordinal import evaluate
from flexible_ordinal.gbm import fit_ordinal_gbm

gbm = fit_ordinal_gbm(
    data.X[train], data.y[train], data.X[valid], data.y[valid], data.X[test],
    classes=data.classes,
)
print(evaluate(gbm, data.X[test], data.y[test]), gbm.diagnostics)
```

They return a `GBMPredictor`. `predict_log_proba(X)` and `predict_proba(X)`
evaluate new rows with the fitted estimators. When `X_test` was passed at fit
time, calling `predict_log_proba()` with no argument returns the stored
predictions for those rows, and `diagnostics` describes them.
`best_iterations` is the selected ensemble size, `stages_run` the largest size
the validation search evaluated, `stop_reason` whether patience (`"patience"`)
or the cap (`"max_iter"`) ended the search, and `history` the validation
losses. For Frank–Hall, `thresholds` gives these per threshold; the overall
sizes are the largest over thresholds, and `stop_reason` is `"max_iter"` if any
threshold reached the cap. The neural `save`/`load` API does not serialize GBM
predictors.

Frank–Hall caveats:

- Nothing ties the binary models together, so the estimated survival curve can
  rise. The helper reports the crossing rate in `diagnostics`, then repairs
  crossings with a running minimum.
- The repair yields a valid distribution but can assign zero probability to an
  observed category, giving infinite test NLL. RPS, accuracy, and rank MAE remain
  finite.
- The optional `floor` argument mixes in a uniform distribution,
  $p\leftarrow(1-\epsilon)p+\epsilon/K$, which makes NLL finite but changes the
  evaluated model; record the value used.
- Frank–Hall selects each binary model by its own validation binary log loss,
  rather than selecting the final distribution by categorical NLL. Comparing it
  with multiclass boosting therefore changes the decomposition, loss, selection
  rule, and repair together.
