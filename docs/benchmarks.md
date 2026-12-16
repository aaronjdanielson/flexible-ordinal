# Benchmarks and baselines

[← README](../README.md) · [Documentation index](README.md)

The reported benchmark results, with their experimental protocol and limits on
interpretation, are in the results report
([PDF](ordinal_results.pdf),
[LaTeX source](ordinal_results.tex)). That comparison is historical: it covers
four neural heads (proportional odds, cumulative, continuation, and softmax)
and the gradient-boosting baselines, and predates the adjacent, log-concave,
s-concave, and interlacing heads. The
[orientation run](#orientation-run-of-the-neural-heads) below covers all ten
neural configurations on the current heads.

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
reported benchmark and are not in its tables; the
[orientation run](#orientation-run-of-the-neural-heads) includes them. Every
configuration on a given dataset and split seed sees identical training,
validation, and test rows. Epoch budgets are set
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

## Orientation run of the neural heads

This run fits all ten neural configurations, including the four heads added
after the reported benchmark, on the seven bundled datasets. It uses one split
and five initialization seeds. Differences between heads therefore include
optimization noise on that split, but not the uncertainty from sampling new
data. Treat it as an orientation table, not a ranking.

The run used `benchmarks/compare.py` at source revision `6a897a2` (version
0.3.0) with its fixed per-dataset budgets and two hidden layers of 32 units.
The split seed was 0 and the initialization seeds were 0 to 4.

The `adjacent` rows come from a rerun for version 0.3.1, once `adjacent` fits
started at the training category frequencies (see the
[changelog](../CHANGELOG.md)). The rerun used the same split, seeds, budgets,
and software. The change leaves the other configurations' training unchanged,
and a repeated `proportional_odds` / `rps` fit on `fireman` matched the
original run.

- The five smaller datasets also ran two order-destroying permutations.
  `wine_white` and `fireman` ran in the natural order only.
- Every configuration on a dataset saw the same training, validation, and test
  rows.
- All 850 fits completed. The software was Python 3.13, PyTorch 2.15, and
  NumPy 2.5, on one CPU thread under macOS on arm64.

The two commands below repeat the run with the current code.

```bash
NEURAL="proportional_odds/nll proportional_odds/cumulative_bce proportional_odds/rps
  softmax/nll continuation/nll cumulative/nll adjacent/nll log_concave/nll
  s_concave/nll interlacing/nll"
python benchmarks/compare.py --datasets esl era lev swd wine_red \
  --seeds 0 1 2 3 4 --permutations 2 --models $NEURAL --output results/neural-small
python benchmarks/compare.py --datasets wine_white fireman \
  --seeds 0 1 2 3 4 --models $NEURAL --output results/neural-large
```

The table gives test NLL in nats per observation (lower is better) for the
natural order, averaged over the five seeds. The number of categories follows
each dataset name.

- **Bold** marks the lowest value in a column. Ranks use the unrounded means.
- † marks a cell where at least one fit reached the epoch cap. All of them are
  on `fireman`: 5 of 5 fits for `adjacent`, 4 of 5 for proportional odds with
  RPS, and 1 of 5 for proportional odds with cumulative BCE. These cells measure
  the budget as well as the model.

| Configuration | esl (9) | era (9) | lev (5) | swd (4) | wine_red (6) | wine_white (7) | fireman (16) | Mean rank |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `proportional_odds` / `nll` | 0.725 | 1.805 | 0.896 | 0.914 | 0.905 | 1.050 | 1.291 | 4.4 |
| `proportional_odds` / `cumulative_bce` | **0.717** | 1.814 | 0.900 | 0.912 | 0.905 | 1.054 | **1.289†** | 4.7 |
| `proportional_odds` / `rps` | 0.717 | 1.816 | 0.896 | 0.913 | 0.909 | 1.055 | 1.300† | 6.1 |
| `softmax` / `nll` | 0.761 | 1.810 | 0.881 | 0.913 | 0.912 | 1.052 | 1.306 | 6.4 |
| `continuation` / `nll` | 0.787 | 1.814 | 0.878 | 0.915 | 0.910 | 1.050 | 1.301 | 6.7 |
| `cumulative` / `nll` | 0.759 | 1.811 | 0.859 | 0.911 | 0.901 | **1.043** | 1.299 | 3.4 |
| `adjacent` / `nll` | 0.810 | 1.821 | 0.927 | 0.926 | 0.921 | 1.069 | 1.300† | 9.3 |
| `log_concave` / `nll` | 0.765 | 1.831 | 0.862 | **0.901** | **0.897** | 1.052 | 1.292 | 4.6 |
| `s_concave` / `nll` | 0.719 | 1.820 | **0.855** | 0.903 | 0.898 | 1.050 | 1.293 | 3.3 |
| `interlacing` / `nll` | 0.732 | **1.804** | 0.882 | 0.917 | 0.925 | 1.048 | 1.302 | 6.0 |

- **Spread across seeds.** The seed standard deviation of test NLL ranges from
  0.0006 to 0.029 nats. On this evidence, many neighboring values in a column
  cannot be told apart.
- **No head is best everywhere.**
  - `s_concave` and `cumulative` have the best mean ranks.
  - The unimodal shape-restricted heads, `log_concave` and `s_concave`, are best
    on `lev`, `swd`, and `wine_red`.
  - Proportional odds trained with cumulative BCE is best on `esl` and on
    `fireman`, where one of its five fits reached the cap.
- **Interlacing.**
  - It is best on `era`, second on `wine_white`, ninth on `swd` and
    `fireman`, and last on `wine_red`.
  - Paired by seed, it beats `continuation` in 18 of 35 fits and `softmax` in
    19 of 35.
  - Its largest gain over `continuation`, 0.054 nats on `esl`, comes on the
    dataset where `continuation` does better with scrambled orders than with
    the natural one (next table). There, continuation's fixed direction
    hurts.
- **Adjacent.**
  - Starting at the training frequencies lowered its test NLL on six of the
    seven datasets, by about 0.01 to 0.07 nats. On `fireman`, where every fit
    still reaches the epoch cap, it rose by 0.0005.
  - It is still last on four datasets and ninth on `era` and `wine_red`.
  - Its median run fell from 967 epochs to 617, within the 552 to 736 of the
    other configurations, but on `esl` it still runs about 4,000.
  - Proportional odds also has one shared score and is better on all seven
    datasets, so this run cannot separate slower optimization from a worse
    model.

The next table gives the permutation penalty: test NLL under the two
order-destroying permutations minus test NLL in the natural order, averaged over
seeds. A positive value means the head did better with the true order.

| Configuration | esl | era | lev | swd | wine_red |
| --- | ---: | ---: | ---: | ---: | ---: |
| `proportional_odds` / `nll` | +0.696 | +0.219 | +0.321 | +0.229 | +0.234 |
| `proportional_odds` / `cumulative_bce` | +0.705 | +0.212 | +0.321 | +0.233 | +0.251 |
| `proportional_odds` / `rps` | +0.704 | +0.208 | +0.324 | +0.229 | +0.236 |
| `softmax` / `nll` | -0.009 | -0.003 | +0.001 | +0.001 | +0.002 |
| `continuation` / `nll` | -0.061 | -0.006 | +0.013 | +0.008 | +0.014 |
| `cumulative` / `nll` | -0.018 | +0.002 | +0.035 | +0.012 | +0.022 |
| `adjacent` / `nll` | +0.663 | +0.197 | +0.303 | +0.230 | +0.223 |
| `log_concave` / `nll` | +0.573 | +0.323 | +0.352 | +0.296 | +0.420 |
| `s_concave` / `nll` | +0.523 | +0.326 | +0.308 | +0.291 | +0.352 |
| `interlacing` / `nll` | +0.074 | +0.010 | +0.018 | -0.009 | +0.001 |

- **Heads that rely on the order.** Proportional odds, `adjacent`,
  `log_concave`, and `s_concave` lose 0.2 to 0.7 nats when the order is
  scrambled. Each restricts the shape of the distribution along the order.
- **Heads that barely use it.** `softmax`, `continuation`, `cumulative`, and
  `interlacing` lose at most 0.074 nats, and sometimes do better under a
  scrambled order. Each can represent any distribution over the categories.
  With a flexible network, the order then enters only through the
  parameterization, and these heads behave close to unrestricted classifiers.
- **Penalty is not benefit.** As noted above, sensitivity to the order is a
  different comparison from predictive benefit. The ranks in the first table
  are the measure of benefit.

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
