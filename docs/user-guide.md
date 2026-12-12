# User guide

[← README](../README.md) · [Documentation index](README.md)

This guide covers the end-to-end workflow: preparing inputs, fitting, reading the
training history, predicting, and saving models. For the probability models
themselves, see [Models and training objectives](models.md).

- [Input requirements and preprocessing](#input-requirements-and-preprocessing)
- [Fitting a model](#fitting-a-model)
- [Training history and checkpoint selection](#training-history-and-checkpoint-selection)
- [Optimizer and regularization](#optimizer-and-regularization)
- [Prediction](#prediction)
- [Saving and loading](#saving-and-loading)
- [Reproducibility](#reproducibility)
- [Custom training loops](#custom-training-loops)

## Input requirements and preprocessing

- `X` must be a nonempty, finite numeric matrix. Every split must use the same
  features in the same column order.
- `classes` explicitly lists labels from lowest to highest. Labels may be strings
  or integers; their numerical spacing is not used. The order is never inferred
  by sorting.
- Every declared category must appear in the training data. Validation and test
  data may contain a subset of the declared categories.
- Fit imputation and categorical encoding on training rows, then apply the fitted
  transformations to validation, test, and future rows. The core API does not
  accept missing predictors or string-valued predictor columns.
- `fit()` learns means and population standard deviations from training rows
  only. Constant columns receive scale one. Set `standardize=False` if an external
  pipeline already performs scaling; do not add an intercept column.
- Features are converted to float64 before centering and scaling, so
  large-offset predictors such as Unix timestamps keep their distinctions. Only
  the standardized values are cast to the parameter dtype.

For grouped or temporal observations, construct suitable partitions before
calling `fit()`. The provided [`stratified_split`](datasets.md#splitting) is
intended for ungrouped observations.

## Fitting a model

```python
from flexible_ordinal import fit

result = fit(
    X_train, y_train, X_valid, y_valid,
    classes=("poor", "fair", "good", "excellent"),
    head="proportional_odds",
    loss="nll",
    hidden_dims=(32, 32),
    epochs=1000,
    patience=100,
    seed=42,
)
```

| Argument | Default | Meaning |
| --- | --- | --- |
| `X_train`, `y_train` | required | Training features `(n, d)` and labels |
| `X_valid`, `y_valid` | required | Validation rows; they select the checkpoint and the stopping epoch |
| `classes` | required (keyword) | Labels from lowest to highest |
| `head` | `"proportional_odds"` | Probability head; see [models](models.md#probability-heads) |
| `loss` | `"nll"` | Training objective; see [models](models.md#training-objectives) |
| `head_options` | `None` | Reserved for head-specific options. No current head accepts any, so a non-empty dict raises `ValueError` |
| `hidden_dims` | `(32, 32)` | Widths of the shared MLP (SiLU activations). `()` gives a linear feature-to-head model |
| `epochs` | `200` | Maximum number of epochs |
| `batch_size` | `128` | Minibatch size |
| `learning_rate` | `1e-3` | Adam learning rate |
| `weight_decay` | `1e-4` | Adam weight decay; see [below](#optimizer-and-regularization) |
| `patience` | `20` | Epochs without an improvement greater than `min_delta` before stopping |
| `min_delta` | `1e-4` | Validation-NLL improvement required to reset the patience counter |
| `seed` | `0` | Seeds initialization and minibatch order |
| `standardize` | `True` | Learn feature means and scales from the training rows |

Test rows must be kept outside this call. Training runs on CPU.

`fit()` returns a `FitResult` with these attributes:

| Attribute | Meaning |
| --- | --- |
| `predictor` | A `Predictor` holding the restored best checkpoint |
| `history` | One record per executed epoch |
| `best_epoch` | Epoch with the smallest validation NLL (the restored checkpoint) |
| `stop_reason` | `"patience"` if early stopping ended training, `"max_epochs"` if the epoch cap did |
| `epochs_run` | Number of epochs executed, equal to `len(history)` |
| `head`, `loss` | The head and loss used |

The epoch budgets in the examples are for illustration. Select budgets and
stopping rules using training and validation information for a substantive
comparison.

## Training history and checkpoint selection

Each history record contains `epoch`, `train_objective`, `train_nll`,
`valid_nll`, and `valid_rps`.

Early stopping counts epochs without an improvement greater than `min_delta`.
The returned checkpoint has the smallest recorded validation NLL, including
smaller improvements that do not reset the patience counter. `best_epoch` is
therefore distinct from the number of epochs actually executed.

Record `best_epoch`, `epochs_run`, `stop_reason`, and the epoch cap. A run with
`stop_reason == "max_epochs"` was ended by the budget rather than by early
stopping, and its history should be reviewed before it is compared with runs
that stopped early.

An early-stopping event is a model-selection decision, not a proof of optimizer
convergence. These fits are not MCMC chains and have no burn-in period.

## Optimizer and regularization

The optimizer is Adam. Weight decay applies to the network parameters, excluding
a head's input-independent parameters: the proportional-odds cutpoint gaps,
the adjacent-category intercepts, and the s-concave shape parameter. Decaying
those would shrink the fitted distribution toward evenly spaced cutpoints, equal
adjacent odds, or a particular tail index. The
cumulative head's gap-generating network weights are penalized. Equal numerical weight decay
therefore need not induce equivalent regularization across heads or loss scales.

## Prediction

All probability columns follow `predictor.classes`. Predictions are returned as
NumPy arrays.

| Method | Output |
| --- | --- |
| `predict_log_proba(X, batch_size=1024)` | Category log probabilities, shape `(n, K)` |
| `predict_proba(X)` | Category probabilities, shape `(n, K)` |
| `predict_cdf(X)` | $P(Y\leq k\mid X)$ for the first $K-1$ categories, shape `(n, K-1)` |
| `predict(X, rule="mode")` | Labels chosen to minimize conditional 0–1 loss |
| `predict(X, rule="median")` | Labels chosen to minimize conditional absolute rank loss |
| `sample(X, n_draws=10, seed=7)` | Conditional outcome draws, shape `(n, 10)` |

Predicted log probabilities are checked to be finite and to sum to one; a
violation raises `FloatingPointError` rather than being silently renormalized.

`sample()` draws outcomes from the conditional distribution at the fitted
parameters. These are not Bayesian posterior draws, and they do not account for
parameter uncertainty; Bayesian posterior sampling and multiple-imputation
inference are outside the current implementation.

## Saving and loading

```python
from flexible_ordinal import load, save

save(result.predictor, "artifacts/ordinal.pt")
restored = load("artifacts/ordinal.pt")
probabilities = restored.predict_proba(X_test)
```

Save/load preserves the network architecture, head, weights, parameter dtype,
feature scaling, and class order. Checkpoints support prediction; they do not
store optimizer state for resuming training. Feature names and external
preprocessing objects remain the caller's responsibility.

`load()` reads checkpoints with PyTorch's weights-only loader and restores them on
CPU. Checkpoints written by v0.1.0 (format 1) are migrated explicitly on load.

## Reproducibility

`seed` controls parameter initialization and minibatch order. `fit()` uses a
local random-number context, so it neither depends on nor changes the caller's
global PyTorch random state. Bitwise reproducibility is not guaranteed across
PyTorch versions or platforms; the example and benchmark scripts additionally fix
`torch.set_num_threads(1)`.

For a research comparison, record the realized splits, configuration,
preprocessing, history, budget status, predictions, and software versions
(`flexible_ordinal.__version__`, PyTorch, and NumPy).

## Custom training loops

`OrdinalModel` is a standard `torch.nn.Module` whose `forward(X)` returns category
log probabilities. In a custom training loop, categorical NLL is
`torch.nn.functional.nll_loss(model(X), y_ranks)`, with integer targets indexed
from zero in the `classes` order. The functions in `flexible_ordinal.LOSSES` take
the same `(log_p, y_ranks)` arguments.

```python
import numpy as np
import torch
from torch.nn import functional as F

from flexible_ordinal import OrdinalModel, Predictor

rng = np.random.default_rng(0)
X = torch.as_tensor(rng.normal(size=(200, 3)))
y_ranks = torch.as_tensor(rng.integers(0, 4, size=200))
classes = ("poor", "fair", "good", "excellent")

model = OrdinalModel(n_features=3, n_classes=4, hidden_dims=(16,), head="continuation")
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
for _ in range(50):
    optimizer.zero_grad()
    loss = F.nll_loss(model(X), y_ranks)
    loss.backward()
    optimizer.step()

predictor = Predictor(model, classes)
print(predictor.predict_proba(X[:3].numpy()))
```

A freshly constructed `OrdinalModel` applies identity scaling; `fit()` is what
sets its `feature_mean` and `feature_scale` buffers from the training rows.
The `proportional_odds` and `softmax` heads return log probabilities in the
parameter dtype (float32 by default), while the other heads return float64.
