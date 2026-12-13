# User guide

[← README](../README.md) · [Documentation index](README.md)

This guide covers the end-to-end workflow: preparing inputs, fitting, choosing a
head, reading the training history, predicting, and saving models. For the
probability models themselves, see [Models and training objectives](models.md).

- [Two interfaces](#two-interfaces)
- [The estimator](#the-estimator)
- [Input requirements and preprocessing](#input-requirements-and-preprocessing)
- [Fitting with explicit validation rows](#fitting-with-explicit-validation-rows)
- [Choosing a head](#choosing-a-head)
- [Sample weights](#sample-weights)
- [Training history, checkpoint selection, and progress output](#training-history-checkpoint-selection-and-progress-output)
- [Optimizer and regularization](#optimizer-and-regularization)
- [Prediction](#prediction)
- [Linear models and statistical inference](#linear-models-and-statistical-inference)
- [Saving and loading](#saving-and-loading)
- [Reproducibility](#reproducibility)
- [Custom training loops](#custom-training-loops)

## Two interfaces

`OrdinalClassifier` is a scikit-learn-style estimator: `fit(X, y)` holds out a
stratified share of the rows to choose the training epoch, then `predict`,
`predict_proba`, and `score` work on new rows. It needs no validation split, and
it works in scikit-learn pipelines, grid searches, and cross-validation.

`fit()` is the function underneath. It takes explicit training and validation
rows and returns a `FitResult` with the fitted `Predictor` and the training
history. `select_head()` runs `fit()` for several heads and keeps the best. Use
these when you control the split yourself, as the benchmark scripts do.

Both interfaces fit the same models with the same training settings.

## The estimator

```python
from flexible_ordinal import OrdinalClassifier

classes = ["poor", "fair", "good", "excellent"]  # lowest to highest
model = OrdinalClassifier(
    classes=classes,
    head="proportional_odds",
    hidden_dims=(32, 32),
    epochs=1000,
    patience=100,
    learning_rate=1e-3,
    weight_decay=1e-4,
    optimizer="adam",
    random_state=42,
)
model.fit(X_train, y_train)
probabilities = model.predict_proba(X_test)  # columns follow model.classes_
```

Constructor arguments are stored unchanged and checked when `fit` runs, as in
scikit-learn. Besides the [training settings of `fit()`](#fitting-with-explicit-validation-rows),
the estimator takes:

| Argument | Default | Meaning |
| --- | --- | --- |
| `head` | `"proportional_odds"` | A head name, a list of names to choose among, or `"auto"` for every head; see [Choosing a head](#choosing-a-head) |
| `classes` | `None` | Labels from lowest to highest. Optional for integer labels and ordered pandas Categoricals; see [below](#input-requirements-and-preprocessing) |
| `validation_fraction` | `0.2` | Share of the rows held out, stratified by category, to choose the epoch and head |
| `random_state` | `0` | Seeds the held-out split, initialization, and minibatch order; `None` draws a new seed for each fit |

`fit(X, y, sample_weight=None, *, X_val=None, y_val=None, sample_weight_val=None)`
accepts explicit validation rows instead of the held-out share; every row of `X`
then trains the model. After fitting, the estimator has these attributes:

| Attribute | Meaning |
| --- | --- |
| `classes_` | Category labels from lowest to highest |
| `n_features_in_`, `feature_names_in_` | Number of features, and column names when `X` was a DataFrame |
| `head_`, `head_scores_` | The fitted head, and each candidate head's validation NLL |
| `predictor_` | The fitted `Predictor`, for `save`, `evaluate`, and `calibration` |
| `history_`, `best_epoch_`, `n_iter_`, `stop_reason_` | Training record of the fitted head; see [below](#training-history-checkpoint-selection-and-progress-output) |

`score(X, y, sample_weight=None)` returns the mean log-likelihood per row, the
negative of the NLL that `evaluate` reports. Higher is better, as scikit-learn's
model-selection tools expect, so `GridSearchCV` and `cross_val_score` rank
models by log-likelihood unless you pass another `scoring`.

```python
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

preprocess = make_column_transformer(
    (SimpleImputer(), ["age", "income"]),
    (OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["region"]),
)
pipeline = make_pipeline(preprocess, OrdinalClassifier(classes=classes))
grid = {
    "ordinalclassifier__head": ["proportional_odds", "adjacent", "log_concave"],
    "ordinalclassifier__learning_rate": [1e-3, 1e-2],
}
search = GridSearchCV(pipeline, grid, cv=5).fit(X_train, y_train)
```

The encoder is told to return a dense array because the estimator does not
accept sparse input. scikit-learn is not a dependency of the package; install
it to use these tools.
When it is installed, it recognizes `OrdinalClassifier` as a classifier, so
cross-validation stratifies the folds by category.

## Input requirements and preprocessing

- `X` must be a nonempty, finite numeric matrix: a NumPy array, a pandas
  DataFrame, or a nested list. Every split must use the same features in the
  same column order. Sparse matrices are not accepted.
- Category order. `fit()` requires `classes`, listing labels from lowest to
  highest. Labels may be strings or integers; their numerical spacing is not
  used. `OrdinalClassifier` infers the order only where it is unambiguous:
  integer labels are sorted numerically, and an ordered pandas Categorical
  supplies its categories. String labels need `classes=`, because sorting
  `["good", "fair", "poor"]` alphabetically would not give their order.
- Every declared category must appear in the training data. Validation and test
  data may contain a subset of the declared categories.
- Missing values and categorical predictors need preprocessing. Fit imputation
  and encoding on training rows, then apply them to validation, test, and future
  rows. A scikit-learn `Pipeline`, as above, does this automatically, including
  within each cross-validation fold.
- Features are standardized with means and population standard deviations
  learned from the training rows only. Constant columns receive scale one. Set
  `standardize=False` if an external pipeline already scales the inputs; do not
  add an intercept column.
- Features are converted to float64 before centering and scaling, so
  large-offset predictors such as Unix timestamps keep their distinctions. Only
  the standardized values are cast to the parameter dtype.

For grouped or temporal observations, construct suitable partitions before
fitting, and pass them to `fit()` or as `X_val` and `y_val`. The estimator's
held-out share and the provided [`stratified_split`](datasets.md#splitting) are
intended for ungrouped observations.

## Fitting with explicit validation rows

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
    learning_rate=1e-3,
    weight_decay=1e-4,
    optimizer="adam",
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
| `hidden_dims` | `(32, 32)` | Widths of the shared MLP (SiLU activations). `()` gives a linear model |
| `epochs` | `200` | Maximum number of epochs |
| `batch_size` | `128` | Minibatch size |
| `learning_rate` | `1e-3` | Optimizer step size |
| `weight_decay` | `1e-4` | Weight decay on the network weights; see [below](#optimizer-and-regularization) |
| `optimizer` | `"adam"` | `"adam"`, `"adamw"`, `"sgd"`, `"rmsprop"`, or a `torch.optim` class; see [below](#optimizer-and-regularization) |
| `optimizer_options` | `None` | Further optimizer arguments, such as `{"momentum": 0.9}` |
| `patience` | `20` | Epochs without an improvement greater than `min_delta` before stopping |
| `min_delta` | `1e-4` | Validation-NLL improvement required to reset the patience counter |
| `seed` | `0` | Seeds initialization and minibatch order |
| `standardize` | `True` | Learn feature means and scales from the training rows |
| `sample_weight`, `sample_weight_valid` | `None` | Row weights; see [Sample weights](#sample-weights) |
| `verbose` | `0` | Print progress every `verbose` epochs; see [below](#training-history-checkpoint-selection-and-progress-output) |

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

## Choosing a head

The heads make different structural assumptions, described in
[Models and training objectives](models.md#probability-heads). To let the data
choose, fit several and keep the one with the lowest validation NLL:

```python
model = OrdinalClassifier(head="auto").fit(X_train, y_train)  # every head
model = OrdinalClassifier(head=["proportional_odds", "log_concave"]).fit(X_train, y_train)
print(model.head_, model.head_scores_)
```

With explicit validation rows, `select_head()` does the same:

```python
from flexible_ordinal import select_head

selection = select_head(X_train, y_train, X_valid, y_valid, classes=classes,
                        heads=["proportional_odds", "adjacent", "log_concave"],
                        epochs=1000, patience=100)
print(selection.head, selection.scores)     # the winner, and every validation NLL
predictor = selection.predictor
```

Every candidate uses the same rows, seed, and training settings, so the
comparison isolates the probability model. `"auto"` and the default of
`select_head()` include the unordered `softmax` control, which shows whether
the ordinal structure helps at all. Ties go to the head listed first.

The validation rows both stop each fit and choose among the heads, so the
winning validation NLL is slightly optimistic. Score the selected model on test
rows that took no part in either decision.

## Sample weights

Both interfaces accept nonnegative row weights, such as survey weights or
inverse-probability weights:

```python
model = OrdinalClassifier(classes=classes).fit(X_train, y_train, sample_weight=w_train)
result = fit(X_train, y_train, X_valid, y_valid, classes=classes,
             sample_weight=w_train, sample_weight_valid=w_valid)
```

Within each minibatch the training objective becomes the weighted mean
`sum(w * loss) / sum(w)`, so only relative weights matter. Validation weights,
when given, weight the validation NLL that chooses the epoch and the head. The
estimator splits `sample_weight` along with the rows it holds out, so the held-out
rows keep their weights.

Some details:

- Every category needs a positive total weight in the training rows.
- Minibatches whose rows all have zero weight are skipped.
- Feature standardization stays unweighted.
- Integer weights act like repeated rows in the loss, but a weighted fit is not
  bit-identical to a fit on repeated rows, because the minibatches and the
  held-out split differ.

## Training history, checkpoint selection, and progress output

Each history record contains `epoch`, `train_objective`, `train_nll`,
`valid_nll`, and `valid_rps`. The estimator stores it as `history_`.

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

`verbose=n` prints the training objective and validation NLL every `n` epochs,
and a summary when training ends:

```text
Epoch   50: train nll 1.3100, valid NLL 1.2712
Epoch  100: train nll 1.2792, valid NLL 1.2345
Epoch  150: train nll 1.2651, valid NLL 1.2167
Epoch  200: train nll 1.2589, valid NLL 1.2068
Epoch  250: train nll 1.2571, valid NLL 1.2025
Stopped after 256 epochs (patience); restored epoch 236, valid NLL 1.2019.
```

## Optimizer and regularization

The default optimizer is Adam. `optimizer` selects another by name, from
`flexible_ordinal.OPTIMIZERS`, or accepts any `torch.optim.Optimizer` class or
a function that builds one:

```python
fit(..., optimizer="adamw", weight_decay=1e-2)
fit(..., optimizer="sgd", learning_rate=0.05, optimizer_options={"momentum": 0.9, "nesterov": True})
fit(..., optimizer=torch.optim.NAdam, optimizer_options={"momentum_decay": 4e-3})
OrdinalClassifier(optimizer="rmsprop", learning_rate=1e-3)
```

The optimizer is built as
`optimizer(param_groups, lr=learning_rate, **optimizer_options)`. Set the step
size and weight decay with `learning_rate` and `weight_decay`; passing `lr` or
`weight_decay` in `optimizer_options` raises `ValueError`. `weight_decay` is the
optimizer's own option: an L2 penalty added to the gradient for Adam, SGD, and
RMSprop, and decoupled decay for AdamW, so a given value regularizes
differently under each. An optimizer without a `weight_decay` option, such as
`torch.optim.Rprop`, needs `weight_decay=0`. LBFGS, which re-evaluates the loss
within each step, does not fit the minibatch loop and is rejected.

Weight decay applies to the network parameters, excluding a head's
input-independent parameters: the proportional-odds cutpoint gaps, the
adjacent-category intercepts, and the s-concave shape parameter. Decaying those
would shrink the fitted distribution toward evenly spaced cutpoints, equal
adjacent odds, or a particular tail index. The cumulative head's gap-generating
network weights are penalized. Equal numerical weight decay therefore need not
induce equivalent regularization across heads or loss scales.

## Prediction

`Predictor` (`result.predictor`, or the estimator's `predictor_`) and
`OrdinalClassifier` have the same prediction methods. All probability columns
follow the class order (`predictor.classes`, or the estimator's `classes_`), and
predictions are returned as NumPy arrays.

| Method | Output |
| --- | --- |
| `predict_log_proba(X)` | Category log probabilities, shape `(n, K)` |
| `predict_proba(X)` | Category probabilities, shape `(n, K)` |
| `predict_cdf(X)` | $P(Y\leq k\mid X)$ for the first $K-1$ categories, shape `(n, K-1)` |
| `predict(X, rule="mode")` | Labels chosen to minimize conditional 0–1 loss |
| `predict(X, rule="median")` | Labels chosen to minimize conditional absolute rank loss |
| `predict_expected(X, scores=None)` | Expected numeric score $\sum_k p_k(x)\,s_k$, shape `(n,)` |
| `sample(X, n_draws=10, seed=7)` | Conditional outcome draws, shape `(n, 10)` |

`predict_expected` is the one method that gives the categories numeric values:
integer labels are used as they are, and string labels need `scores`, one
number per class, such as `scores=[1, 2, 3, 4]` for a four-point rating. The
result is generally not a category; use `predict` for a label.

`Predictor` methods take `batch_size=1024`, the number of rows evaluated at
once; it bounds memory use and does not change the result.

Predicted log probabilities are checked to be finite and to sum to one; a
violation raises `FloatingPointError` rather than being silently renormalized.

`sample()` draws outcomes from the conditional distribution at the fitted
parameters. These are not Bayesian posterior draws, and they do not account for
parameter uncertainty; Bayesian posterior sampling and multiple-imputation
inference are outside the current implementation.

## Linear models and statistical inference

With `hidden_dims=()` and the default `proportional_odds` head, the model is the
classical proportional-odds (ordered logit) model,
$P(Y \le k \mid x) = \sigma(t_k - x^\top\beta)$. The network stores its weights
on the standardized features, so convert them to the scale of the raw inputs:

```python
import torch

model = OrdinalClassifier(hidden_dims=(), weight_decay=0.0).fit(X_train, y_train)
net = model.predictor_.model
with torch.no_grad():
    w = net.head.score.weight.double().ravel()  # per standardized feature
    b = net.head.score.bias.double()
    mean, scale = net.feature_mean.double(), net.feature_scale.double()
    coef = w / scale                            # beta, per unit of each raw feature
    thresholds = net.cutpoints - b + (coef * mean).sum()  # t_1 < ... < t_{K-1}
```

A positive coefficient shifts the distribution toward higher categories:
`exp(coef[j])` is the factor by which a one-unit increase in feature `j`
multiplies the odds $P(Y > k \mid x) / P(Y \le k \mid x)$, the same for every
$k$.

These are point estimates, and they differ from a textbook maximum-likelihood
fit in three ways. Set `weight_decay=0.0`, or the coefficients are shrunk
toward zero. Early stopping ends training at the best validation epoch rather
than at the optimum of the training likelihood, so a larger `patience` brings
the estimates closer to it. And the estimator trains on the rows it does not
hold out. In a check against statsmodels on 5,000 simulated rows, the
coefficients agreed with its maximum-likelihood estimates to within 0.3
standard errors. The package
reports no standard errors, confidence intervals, or tests; for inference on a
linear model, use a dedicated implementation such as
[`statsmodels.miscmodels.ordinal_model.OrderedModel`](https://www.statsmodels.org/stable/generated/statsmodels.miscmodels.ordinal_model.OrderedModel.html).

## Saving and loading

```python
from flexible_ordinal import load, save

save(result.predictor, "artifacts/ordinal.pt")  # or save(model.predictor_, ...)
restored = load("artifacts/ordinal.pt")
probabilities = restored.predict_proba(X_test)
```

Save/load preserves the network architecture, head, weights, parameter dtype,
feature scaling, and class order. Checkpoints support prediction; they do not
store optimizer state for resuming training. Feature names and external
preprocessing objects remain the caller's responsibility.

`load()` reads checkpoints with PyTorch's weights-only loader and restores them on
CPU. Checkpoints written by v0.1.0 (format 1) are migrated explicitly on load.

A fitted `OrdinalClassifier`, or a whole scikit-learn pipeline containing one,
can also be stored with `pickle` or `joblib`. Unlike `load()`, unpickling runs
code from the file, so unpickle only files you trust, and expect to need the
same package versions that wrote them.

## Reproducibility

`seed` (`random_state` in the estimator) controls parameter initialization and
minibatch order, and the estimator's held-out split. Training uses a local
random-number context, so it neither depends on nor changes the caller's global
PyTorch random state. Bitwise reproducibility is not guaranteed across PyTorch
versions or platforms; the example and benchmark scripts additionally fix
`torch.set_num_threads(1)`.

For a research comparison, record the realized splits, configuration,
preprocessing, history, budget status, predictions, and software versions
(`flexible_ordinal.__version__`, PyTorch, and NumPy).

## Custom training loops

`OrdinalModel` is a standard `torch.nn.Module` whose `forward(X)` returns category
log probabilities. In a custom training loop, categorical NLL is
`torch.nn.functional.nll_loss(model(X), y_ranks)`, with integer targets indexed
from zero in the `classes` order. The functions in `flexible_ordinal.LOSSES` take
`(log_p, y_ranks, sample_weight=None)` arguments.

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
