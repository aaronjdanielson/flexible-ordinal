# Evaluation and calibration

[← README](../README.md) · [Documentation index](README.md)

All metrics are computed from held-out data, without fitting, tuning, or
probability clipping.

## Predictive scores

`evaluate(predictor, X_test, y_test)` returns:

| Key | Definition | Better |
| --- | --- | --- |
| `nll` | Mean negative log probability of the observed category, in nats | lower |
| `rps` | Ranked probability score: mean squared cumulative error, normalized by $K-1$ | lower |
| `accuracy` | Fraction correct under the mode decision rule | higher |
| `rank_mae` | Mean absolute difference between true and predicted category ranks, using the median rule | lower |

NLL is computed directly from stable log probabilities. RPS shares its
definition with the `rps` training loss. Rank MAE uses positions in the declared
`classes` order, so labels such as `(2, 5, 20)` have consecutive ranks.

`evaluate` needs only an object with `predict_log_proba(X)` and `classes`, so the
same code scores a neural `Predictor`, a gradient-boosting predictor from
[`flexible_ordinal.gbm`](benchmarks.md#gradient-boosting-baselines), or stored
predictions.

## Scoring saved predictions

`score_predictions` scores a saved `(n, K)` array of log probabilities without
refitting anything. It returns the same keys as `evaluate`:

```python
from flexible_ordinal import score_predictions

log_p = predictor.predict_log_proba(X_test)
metrics = score_predictions(log_p, y_test, classes=classes)
```

The columns must already follow `classes`. A model fitted under a permuted
category order must have its columns mapped back to the original order first;
see [category-order controls](benchmarks.md#category-order-controls). The rows
must sum to one in probability; otherwise a `FloatingPointError` is raised.

## Calibration

```python
from flexible_ordinal import calibration

reliability = calibration(log_p, y_test, classes=classes, n_bins=10)

print(reliability["cumulative_ece"])
print(reliability["classwise_ece"])
```

The result contains:

| Key | Contents |
| --- | --- |
| `cumulative_ece` | Expected calibration error of the cumulative events $Y\leq k$, averaged over the $K-1$ boundaries |
| `classwise_ece` | Expected calibration error of the events $Y=k$, averaged over the $K$ categories |
| `n_bins` | Number of equal-width bins |
| `rows` | One record per nonempty bin: `kind` (`"cumulative"` or `"classwise"`), `boundary`, `label`, `bin`, `bin_left`, `bin_right`, `count`, `mean_predicted`, `observed_frequency` |

For each event, the error is the count-weighted mean of
$\lvert\text{mean predicted} - \text{observed frequency}\rvert$ over bins.

### Interpreting calibration summaries

- The reliability summaries use equal-width bins and omit empty bins. They
  depend on sample size, binning, and the distribution of predictions.
- A positive empirical ECE can arise under correct probabilities, and there is
  no universal numerical calibration threshold. Even at a fixed sample size,
  number of categories, and binning, the ECE expected from correct
  probabilities depends on the distribution of the forecasts: deterministic
  forecasts that are always right score exactly zero, while spread-out
  forecasts give a positive value that shrinks as $n$ grows. Compare the
  scalars only on the same rows, and prefer the returned bin tables to the
  scalars.
- For a reference value, resample labels from the fitted probabilities on the
  same rows and recompute the ECE. Such a simulation reference requires
  uncertainty intervals, not just its mean.
- Cumulative and class-wise reliability should be examined separately: good
  cumulative calibration does not imply accurate rare-category probabilities.
