# User guide

[← README](../README.md) · [Documentation index](README.md)

This guide covers the end-to-end workflow: preparing inputs, fitting, choosing a
head, reading the training history, predicting, and saving models. For the
probability models themselves, see [Models and training objectives](models.md).

- [Two interfaces](#two-interfaces)
- [Example data](#example-data)
- [The estimator](#the-estimator)
- [scikit-learn pipelines and model selection](#scikit-learn-pipelines-and-model-selection)
- [Input requirements and preprocessing](#input-requirements-and-preprocessing)
- [Configuring the feature network](#configuring-the-feature-network)
- [Using a custom PyTorch encoder](#using-a-custom-pytorch-encoder)
- [Fitting with explicit validation rows](#fitting-with-explicit-validation-rows)
- [Choosing a head](#choosing-a-head)
- [Sample weights](#sample-weights)
- [Training history, checkpoint selection, and progress output](#training-history-checkpoint-selection-and-progress-output)
- [Optimizer and regularization](#optimizer-and-regularization)
- [Prediction](#prediction)
- [Bayesian heads and posterior prediction](#bayesian-heads-and-posterior-prediction)
- [Linear models and statistical inference](#linear-models-and-statistical-inference)
- [Saving and loading](#saving-and-loading)
- [Reproducibility](#reproducibility)
- [Custom training loops and encoders](#custom-training-loops-and-encoders)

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

## Example data

The examples in this guide run in order, as written, on these simulated rows.
The labels are strings, so every fit receives their order through `classes`.

```python
import numpy as np
from flexible_ordinal.datasets import stratified_split

rng = np.random.default_rng(0)
X = rng.normal(size=(1000, 4))
latent = X[:, 0] - 0.7 * X[:, 1] + 0.4 * X[:, 2] * X[:, 3] + rng.logistic(size=1000)
classes = ["poor", "fair", "good", "excellent"]  # lowest to highest
y = np.asarray(classes)[np.digitize(latent, [-1.0, 0.0, 1.0])]

train, valid, test = stratified_split(y, classes, seed=0)  # 60/20/20 by category
X_train, y_train = X[train], y[train]
X_valid, y_valid = X[valid], y[valid]
X_test, y_test = X[test], y[test]
w_train = rng.uniform(0.5, 2.0, size=len(train))  # example row weights
w_valid = rng.uniform(0.5, 2.0, size=len(valid))
```

## The estimator

```python
from flexible_ordinal import OrdinalClassifier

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
| `random_state` | `0` | Seeds the held-out split, initialization, dropout and minibatch order; `None` draws a new seed for each fit |

`fit(X, y, sample_weight=None, *, X_val=None, y_val=None, sample_weight_val=None)`
accepts explicit validation rows instead of the held-out share; every row of `X`
then trains the model. After fitting, the estimator has these attributes:

| Attribute | Meaning |
| --- | --- |
| `classes_` | Category labels from lowest to highest |
| `n_features_in_`, `feature_names_in_` | Number of features, and column names when `X` was a DataFrame |
| `head_`, `head_scores_` | The fitted head, and each candidate head's validation NLL |
| `head_results_` | Each candidate head's `valid_nll`, `best_epoch`, `epochs_run`, and `stop_reason`, including heads not selected |
| `predictor_` | The fitted `Predictor`, for `save` and `calibration` |
| `encoder_` | The fitted feature network of the selected head, also available as `predictor_.model.feature_net` |
| `posterior_` | The [conditional head posterior](#bayesian-heads-and-posterior-prediction), also available as `predictor_.posterior`, or `None` without a Laplace fit |
| `history_`, `best_epoch_`, `n_iter_`, `stop_reason_` | Training record of the fitted head; see [below](#training-history-checkpoint-selection-and-progress-output) |

`score(X, y, sample_weight=None)` returns the mean log-likelihood per row, the
negative of the NLL that `evaluate` reports. `evaluate(model, X_test, y_test)`
accepts the fitted estimator directly.

## scikit-learn pipelines and model selection

scikit-learn is not a dependency of the package; install it to use these
tools. When it is installed, it recognizes `OrdinalClassifier` as a
classifier, so cross-validation stratifies the folds by category. This example
has its own small table with a missing value and a text column:

```python
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

rng = np.random.default_rng(1)
people = pd.DataFrame({
    "age": rng.normal(45, 12, size=500),
    "income": rng.lognormal(10, 0.5, size=500),
    "region": rng.choice(["north", "south", "east", "west"], size=500),
})
utility = 0.05 * (people["age"] - 45) + (people["region"] == "north") + rng.logistic(size=500)
rating = np.asarray(classes)[np.digitize(utility, [-1.0, 0.0, 1.0])]
people.loc[rng.random(500) < 0.1, "income"] = np.nan  # missing values

preprocess = make_column_transformer(
    (SimpleImputer(), ["age", "income"]),
    (OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["region"]),
)
pipeline = make_pipeline(preprocess, OrdinalClassifier(classes=classes))
grid = {
    "ordinalclassifier__head": ["proportional_odds", "adjacent"],
    "ordinalclassifier__weight_decay": [1e-4, 1e-2],
}
search = GridSearchCV(pipeline, grid, cv=3).fit(people, rating)
print(search.best_params_)
```

The encoder returns a dense array because the estimator does not accept sparse
input. Without a `scoring` argument, `GridSearchCV` and `cross_val_score` rank
models by the estimator's `score`, the mean log-likelihood.

**Probability scorers and label order.** The estimator's probability columns
follow `classes_`, the category order. scikit-learn's own probability scorers,
such as `scoring="neg_log_loss"` or `"neg_brier_score"`, assume instead that
the columns follow the sorted labels. For string labels whose order is not
alphabetical, as here, they pair probabilities with the wrong categories and
return wrong scores without any error. Integer labels sort in their ordinal
order, so the two conventions agree for them. Leave `scoring` unset, or use
`ordinal_scorer`, which reads `classes_`, for example to track several metrics:

```python
from flexible_ordinal import ordinal_scorer

scoring = {"log_likelihood": ordinal_scorer("nll"), "rps": ordinal_scorer("rps")}
search = GridSearchCV(pipeline, grid, cv=3, scoring=scoring, refit="log_likelihood")
search.fit(people, rating)
print(search.cv_results_["mean_test_rps"])  # negated RPS: higher is better
```

`ordinal_scorer` accepts the metrics of `evaluate` (`"nll"`, `"rps"`,
`"accuracy"`, `"rank_mae"`) and negates the losses, following scikit-learn's
convention that higher scores are better. `cross_val_predict(...,
method="predict_proba")` re-encodes string labels as integers before fitting,
so with string labels it fails; encode them as integer ranks for that tool.

**Preprocessing and the held-out share.** A pipeline fits its preprocessing on
all the rows passed to `fit`, including the share the estimator then holds out
to choose the epoch, so the imputer has seen those held-out rows. Each
cross-validation fold's test rows stay separate. For strict separation, split
first, fit the preprocessing on the training rows only, and pass the
transformed validation rows to the estimator as `X_val` and `y_val`.

For a standalone script with imputation, one-hot encoding, cross-validation and
a grid search over heads, see
[the scikit-learn example](../examples/sklearn_pipeline.py).

## Input requirements and preprocessing

- Supply a nonempty, dense matrix as a NumPy array, a pandas DataFrame, or a
  nested list. Keep the same columns in the same order across all splits.
  By default every predictor must be finite and numeric. Declare string or
  integer predictors in `categorical_features` to learn embeddings. For a NumPy
  array mixing numbers and strings, use `dtype=object` to preserve both types.
- Category order. `fit()` requires `classes`, listing labels from lowest to
  highest. Labels may be strings or integers; their numerical spacing is not
  used. `OrdinalClassifier` infers the order only where it is unambiguous:
  integer labels are sorted numerically, and an ordered pandas Categorical
  supplies its categories. String labels need `classes=`, because sorting
  `["good", "fair", "poor"]` alphabetically would not give their order.
- Every declared category must appear in the training data. Validation and test
  data may contain a subset of the declared categories.
- Impute missing predictors before fitting. Fit imputation and any external
  encoding on the training rows, then apply them to validation, test, and
  future rows; a scikit-learn `Pipeline`, as above, does this within each
  cross-validation fold. String or integer predictors can instead be declared
  in `categorical_features`, whose embeddings learn their vocabularies from the
  training rows only, after any held-out split; see
  [below](#configuring-the-feature-network).
- Numeric features are standardized with means and population standard deviations
  learned from the training rows only. Constant columns receive scale one. Set
  `standardize=False` if an external pipeline already scales the inputs; do not
  add an intercept column.
- Numeric features are converted to float64 before centering and scaling, so
  large-offset predictors such as Unix timestamps keep their distinctions. Only
  the standardized values are cast to the parameter dtype.

For grouped or temporal observations, construct suitable partitions before
fitting, and pass them to `fit()` or as `X_val` and `y_val`. The estimator's
held-out share and the provided [`stratified_split`](datasets.md#splitting) are
intended for ungrouped observations. `stratified_split` returns every row in
exactly one split, and rejects class lists that would drop or repeat rows.

## Configuring the feature network

`OrdinalClassifier`, `fit()` and `select_head()` accept the same network settings.
The default is a multilayer perceptron (MLP) with two 32-unit SiLU layers.
Use `hidden_dims=(128, 64, 32)` for a tapering network or
`hidden_dims=64, n_layers=3` for three equal layers. Each hidden layer applies
a linear transformation, optional normalization, the activation and then
optional dropout. With `hidden_dims=()` or `n_layers=0` the head receives the
encoded inputs directly, so leave normalization, dropout and residual connections off.

This example predicts a rating from a numeric measurement and a store ID.
The embedding gives each known store four learned coordinates. The network
therefore receives five inputs. A single gate scales the entire store vector.

```python
import numpy as np
from flexible_ordinal import OrdinalClassifier

rng = np.random.default_rng(7)
value = rng.normal(size=240)
store = rng.choice(["north", "south", "west"], size=240)
X_mixed = np.column_stack((value.astype(object), store))
y_mixed = np.digitize(value + (store == "west") + rng.logistic(size=240), [-1, 1])

mixed = OrdinalClassifier(
    hidden_dims=64,
    n_layers=3,
    normalization="layernorm",
    activation="gelu",
    dropout=0.15,
    residual=True,
    categorical_features={1: 4},
    feature_gates=[1],
).fit(X_mixed, y_mixed)

rows = np.array([[0.5, "west"], [0.5, "new_store"]], dtype=object)
print(mixed.predict_proba(rows))
```

- **Embeddings.** Map each categorical column to its embedding width. For a
  DataFrame with a column named `store`, use `categorical_features={"store": 4}`
  and `feature_gates=["store"]`. Integer selectors are zero-based column
  positions. Each column has its own vocabulary fitted only on training rows.
  Inspect the store lookup with `mixed.predictor_.categories.codes[1]`. An unseen
  value such as `"new_store"` receives a zero vector. Categorical inputs bypass
  numeric standardization.
- **Gates.** Use `True` for all input columns or a sequence for selected columns.
  Each selected column learns one multiplier shared across rows. The multiplier
  starts at 0.5 and scales the numeric input after any standardization or
  the full embedding.
  Inspect `net = mixed.predictor_.model` and pair `net.feature_gates` with
  `net.gate_logits.detach().sigmoid()` when gates are enabled. Downstream
  weights can compensate for these scales, so gate values alone cannot
  establish feature importance.
- **Normalization and dropout.** Layer normalization works within each row.
  Batch normalization uses training minibatch statistics and requires
  `batch_size >= 2`. A final batch of one joins the preceding batch.
  Validation and prediction use running batch statistics and disable dropout.
  Input standardization is independent of hidden-layer normalization.
- **Residual connections.** With `residual=True`, each hidden layer adds a
  shortcut from its input to the output of the transformed branch, after
  dropout. In this example, the first shortcut learns a bias-free linear
  projection from five encoded inputs to 64 units. The next two shortcuts
  pass their inputs through unchanged. The same rule applies to tapering
  networks such as `hidden_dims=(128, 64, 32)`.

See [the mixed-feature example](../examples/train_mixed.py) for a full script.

## Using a custom PyTorch encoder

Pass a `torch.nn.Module` as `encoder=` to replace the MLP. The package still
handles preprocessing, attaches the probability head, trains both components
and restores the best validation epoch. This example uses the four numeric
columns from [Example data](#example-data).

```python
from torch import nn

template = nn.Sequential(nn.Linear(X_train.shape[1], 32), nn.GLU())
custom = OrdinalClassifier(classes=classes, encoder=template, head="log_concave")
custom.fit(X_train, y_train, X_val=X_valid, y_val=y_valid)
print(custom.encoder_)
print(custom.sample(X_test[:3], n_draws=5, seed=7))  # three rows, five labels each
```

Each fit and each candidate head starts from a deep copy of `template`,
including any pretrained weights, moved to the CPU and the parameter dtype
(float32 by default). The supplied module remains unchanged. Set the PyTorch
seed before constructing the template to reproduce its initialization.

**Input and output shapes.** Your module receives a dense floating tensor
of shape `(batch, width)` after numeric standardization, categorical
embeddings and feature gates. Return a floating tensor of shape
`(batch, output_width)`, with one feature vector per row. The package infers
the output width by evaluating the encoder on two zero rows in evaluation
mode. In the example, `nn.GLU()` converts 32 columns to 16, so the head
receives 16 features. Leave `hidden_dims`, `n_layers`, `normalization`,
`activation`, `dropout` and `residual` at their defaults. Put any such layers
inside your module. Use `encoder=nn.Identity()` to send the preprocessed
inputs straight to the head.

**Factories.** When the width depends on embeddings, supply a function that
accepts the computed input width and returns a fresh module. The trainer
calls it under the fit seed. In the [mixed example](#configuring-the-feature-network),
one numeric predictor and a four-dimensional store embedding give `width=5`.

```python
from flexible_ordinal import load, save

def build_encoder(width):
    return nn.Sequential(nn.Linear(width, 16), nn.BatchNorm1d(16), nn.GELU())

ratings = OrdinalClassifier(
    encoder=build_encoder, categorical_features={1: 4}, feature_gates=[1],
    random_state=7,
).fit(X_mixed, y_mixed)

save(ratings.predictor_, "artifacts/ratings.pt")
restored = load("artifacts/ratings.pt", encoder=build_encoder)
np.testing.assert_array_equal(restored.predict_proba(rows), ratings.predict_proba(rows))
```

**Pretrained and frozen layers.** The copy keeps each parameter's
`requires_grad` setting, so layers frozen in the template with
`requires_grad_(False)` stay fixed while the rest of the encoder and the head
train. Training still switches every layer between training and evaluation
mode, so a frozen batch normalization layer keeps updating its running
statistics. Weight decay applies to the trainable encoder weights and pulls
them toward zero, not toward their pretrained values; set `weight_decay=0` to
fine-tune without that pull.

`fit()`, `select_head()` and `OrdinalModel` accept the same `encoder=` argument.
For a standalone script, see [the custom encoder example](../examples/train_custom.py).

## Fitting with explicit validation rows

```python
from flexible_ordinal import fit

result = fit(
    X_train, y_train, X_valid, y_valid,
    classes=classes,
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
print(result.best_epoch, result.epochs_run, result.stop_reason)
```

| Argument | Default | Meaning |
| --- | --- | --- |
| `X_train`, `y_train` | required | Training features `(n, d)` and labels |
| `X_valid`, `y_valid` | required | Validation rows; they select the checkpoint and the stopping epoch |
| `classes` | required (keyword) | Labels from lowest to highest |
| `head` | `"proportional_odds"` | Probability head; see [models](models.md#probability-heads) |
| `loss` | `"nll"` | Training objective; see [models](models.md#training-objectives) |
| `laplace` | `False` | Set `True` or pass a `LaplaceConfig` to fit a [Bayesian head](#bayesian-heads-and-posterior-prediction) after selection |
| `head_options` | `None` | Reserved for head-specific options. No current head accepts any, so a non-empty dict raises `ValueError` |
| `frequency_init` | `True` | Start the `proportional_odds` and `adjacent` heads at the training category frequencies; see [models](models.md#proportional-odds). Other heads ignore it |
| `encoder` | `None` | A [PyTorch module or factory](#using-a-custom-pytorch-encoder) to replace the MLP |
| `hidden_dims` | `(32, 32)` | One width per hidden layer, a single width to repeat, or `()` to skip hidden layers |
| `n_layers` | `None` | Number of hidden layers for a repeated width. With `n_layers` alone the width is 32. An integer `hidden_dims` alone gives one layer |
| `normalization` | `None` | `"layernorm"`, `"batchnorm"` or `None` |
| `activation` | `"silu"` | `"silu"`, `"relu"`, `"gelu"`, `"tanh"`, `"elu"`, `"leaky_relu"` or `"identity"` |
| `dropout` | `0.0` | Probability in `[0, 1)` of dropping a hidden activation during training |
| `residual` | `False` | Add an identity or projected shortcut around each hidden layer |
| `feature_gates` | `False` | `True` for all inputs or a sequence of input column positions or names to gate |
| `categorical_features` | `None` | Map input column positions or names to positive embedding widths. See [feature network](#configuring-the-feature-network) |
| `epochs` | `200` | Maximum number of epochs |
| `batch_size` | `128` | Minibatch size |
| `learning_rate` | `1e-3` | Optimizer step size |
| `weight_decay` | `1e-4` | Weight decay on the network weights; see [below](#optimizer-and-regularization) |
| `optimizer` | `"adam"` | `"adam"`, `"adamw"`, `"sgd"`, `"rmsprop"`, or a `torch.optim` class; see [below](#optimizer-and-regularization) |
| `optimizer_options` | `None` | Further optimizer arguments, such as `{"momentum": 0.9}` |
| `patience` | `20` | Epochs without an improvement greater than `min_delta` before stopping |
| `min_delta` | `1e-4` | Validation-NLL improvement required to reset the patience counter |
| `seed` | `0` | Seeds initialization, dropout and minibatch order |
| `standardize` | `True` | Learn numeric feature means and scales from the training rows |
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

The default budget of 200 epochs with a patience of 20 suits quick fits, not
careful comparisons: some heads, proportional odds in particular, can need
thousands of epochs to converge at the default learning rate. Check
`stop_reason` (the estimator warns when the cap ended training), and raise
`epochs` and `patience` until training ends by early stopping.

## Choosing a head

The heads make different structural assumptions, described in
[Models and training objectives](models.md#probability-heads). Every head
accepts the same feature network. This example fits each head on the standard
MLP blocks: each hidden layer applies a linear map, layer normalization, the
activation and dropout, with a residual shortcut around them. All eight fits
use the same rows, seed and settings, and each is scored on the test rows.

```python
mlp = dict(
    classes=classes,
    hidden_dims=(64, 32),
    normalization="layernorm",
    activation="silu",
    dropout=0.1,
    residual=True,
    epochs=500,
    patience=50,
    random_state=0,
)
heads = {
    "proportional_odds": OrdinalClassifier(head="proportional_odds", **mlp),
    "cumulative": OrdinalClassifier(head="cumulative", **mlp),
    "continuation": OrdinalClassifier(head="continuation", **mlp),
    "adjacent": OrdinalClassifier(head="adjacent", **mlp),
    "log_concave": OrdinalClassifier(head="log_concave", **mlp),
    "s_concave": OrdinalClassifier(head="s_concave", **mlp),
    "interlacing": OrdinalClassifier(head="interlacing", **mlp),
    "softmax": OrdinalClassifier(head="softmax", **mlp),
}
for name, estimator in heads.items():
    estimator.fit(X_train, y_train, X_val=X_valid, y_val=y_valid)
    print(f"{name:18} test log-likelihood {estimator.score(X_test, y_test):.4f}")
```

Some heads expose their structure. The proportional-odds head has ordered
global cutpoints, the s-concave head a learned shape parameter, and the
interlacing head one gate per boundary, whose sum plus one is the expected
rank on the 1–4 scale:

```python
import torch

with torch.no_grad():
    print(heads["proportional_odds"].predictor_.model.cutpoints)  # the first is 0
    print(heads["s_concave"].predictor_.model.head.shape)  # s < 0
    net = heads["interlacing"].predictor_.model
    gates = net.head.logits(net.shared_features(torch.as_tensor(X_test[:3]))).sigmoid()
    print(1 + gates.sum(dim=1))
print(heads["interlacing"].predictor_.predict_expected(X_test[:3], scores=[1, 2, 3, 4]))
```

To let the data choose, fit several and keep the one with the lowest
validation NLL:

```python
model = OrdinalClassifier(classes=classes, head="auto",  # every head
                          epochs=1000, patience=100).fit(X_train, y_train)
print(model.head_, model.head_scores_)
for head, status in model.head_results_.items():
    print(head, status["stop_reason"], status["best_epoch"], status["epochs_run"])

model = OrdinalClassifier(classes=classes, head=["proportional_odds", "log_concave"],
                          epochs=1000, patience=100).fit(X_train, y_train)
```

With explicit validation rows, `select_head()` does the same:

```python
from flexible_ordinal import select_head

selection = select_head(X_train, y_train, X_valid, y_valid, classes=classes,
                        heads=["proportional_odds", "adjacent", "log_concave"],
                        epochs=1000, patience=100)
print(selection.head, selection.scores)  # the winner, and every validation NLL
predictor = selection.predictor
```

Every candidate uses the same rows, seed, and training settings, so the
comparison isolates the probability model. `"auto"` and the default of
`select_head()` include the unordered `softmax` control, which shows whether
the ordinal structure helps at all. Ties go to the head listed first.

The comparison is only as fair as each candidate's training. A head whose
training ended at the epoch cap was still improving, and may lose to a head
that converged faster rather than to a better model. When that happens the
estimator issues a `ConvergenceWarning` naming the heads, and `head_results_`
(or `selection.results` for `select_head`) records each candidate's stop
reason. The warning derives from scikit-learn's `ConvergenceWarning` when
scikit-learn is installed, so the usual warning filters apply.

The validation rows both stop each fit and choose among the heads, so the
winning validation NLL is slightly optimistic, and with few validation rows the
choice itself is noisy. Score the selected model on test rows that took no part
in either decision.
[The head comparison example](../examples/compare_heads.py) does this on a
public benchmark, and prints every head's test scores, stop reason, and a
reliability table for the selected head.

## Sample weights

Both interfaces accept nonnegative row weights, such as survey weights or
inverse-probability weights:

```python
model = OrdinalClassifier(classes=classes).fit(X_train, y_train, sample_weight=w_train)
result = fit(X_train, y_train, X_valid, y_valid, classes=classes,
             sample_weight=w_train, sample_weight_valid=w_valid)
```

Training minimizes the weighted mean loss over the training rows,
$\sum_i w_i \ell_i / \sum_i w_i$, so only relative weights matter. Each
minibatch $B$ contributes $\sum_{i \in B} w_i \ell_i / (|B|\,\bar w)$, where
$\bar w$ is the mean weight over all training rows. On average over the random
minibatches, this equals the weighted mean loss, so each row's influence is
proportional to its weight however the rows fall into batches. Validation
weights, when given, weight the validation NLL that chooses the epoch and the
head. The estimator splits `sample_weight` along with the rows it holds out, so
the held-out rows keep their weights.

Some details:

- Every category needs a positive total weight in the training rows.
- A minibatch whose rows all have zero weight is skipped: no optimizer step is
  taken, so weight decay and optimizer momentum do not advance for it.
- Numeric standardization and batch normalization statistics are unweighted.
  Zero-weight rows in a batch with positive total weight can still affect
  batch normalization.
- Integer weights act like repeated rows in the loss, but a weighted fit is not
  bit-identical to a fit on repeated rows, because the minibatches and the
  held-out split differ.
- `evaluate`, `score_predictions`, and `calibration` count every row equally.
  For a weighted test log-likelihood, use
  `OrdinalClassifier.score(X, y, sample_weight=w)`.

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
import torch

data = (X_train, y_train, X_valid, y_valid)
fit(*data, classes=classes, optimizer="adamw", weight_decay=1e-2)
fit(*data, classes=classes, optimizer="sgd", learning_rate=0.05,
    optimizer_options={"momentum": 0.9, "nesterov": True})
fit(*data, classes=classes, optimizer=torch.optim.NAdam,
    optimizer_options={"momentum_decay": 4e-3})
model = OrdinalClassifier(classes=classes, optimizer="rmsprop").fit(X_train, y_train)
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
adjacent odds, or a particular value of the shape parameter. The cumulative
head's gap-generating network weights are penalized. Equal numerical weight
decay therefore need not induce equivalent regularization across heads or loss
scales.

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

```python
predictor = result.predictor
print(predictor.predict(X_test[:3]), predictor.predict(X_test[:3], rule="median"))
print(predictor.predict_expected(X_test[:3], scores=[1, 2, 3, 4]))  # on a 1-4 scale
```

`predict_expected` is the one method that gives the categories numeric values:
integer labels are used as they are, and string labels need `scores`, one
number per class, such as `scores=[1, 2, 3, 4]` for a four-point rating. The
result is generally not a category; use `predict` for a label.

`Predictor` methods take `batch_size=1024`, the number of rows evaluated at
once; it bounds memory use and does not change the result.

Predicted log probabilities are checked to be finite and to sum to one; a
violation raises `FloatingPointError` rather than being silently renormalized.

`sample()` draws labels from each row's predicted distribution with the
fitted parameters held fixed. Increasing `n_draws` simulates more outcomes
under that one fit.

## Bayesian heads and posterior prediction

Use `laplace=True` with `OrdinalClassifier`, `fit()` or `select_head()` to
include uncertainty in the head parameters. All eight heads support this
option. The package first selects the epoch and head as usual. It then
freezes preprocessing, embeddings, gates and the encoder in evaluation mode
and fits the selected head's posterior on **training rows only**. Validation
rows influence selection but contribute no likelihood terms to this fit.

```python
from flexible_ordinal import LaplaceConfig

bayes = OrdinalClassifier(
    classes=classes,
    head="proportional_odds",
    laplace=LaplaceConfig(prior_scale=1.0),
    random_state=7,
).fit(X_train, y_train, X_val=X_valid, y_val=y_valid)

# Approximate 90% credible interval for P(excellent) for the first test row.
prob = bayes.sample_posterior_proba(X_test[:1], n_draws=1000, seed=7)
print(np.quantile(prob[0, :, -1], [0.05, 0.95]))

# Approximate 90% predictive interval for the count of excellent ratings.
labels = bayes.sample_posterior_predictive(X_test[:20], n_draws=1000, seed=7)
print(np.quantile((labels == "excellent").sum(axis=0), [0.05, 0.95]))

mean_prob = bayes.predict_posterior_proba(X_test[:20], n_draws=1000, seed=7)
```

The estimator and its `Predictor` both offer these methods. Each accepts
`X`, `n_draws=1000`, `seed=None` and `batch_size=1024`. For $n$ rows, $D$
draws and $K$ categories, probability columns follow the fitted class order.

| Method | Shape | Interpretation |
| --- | --- | --- |
| `sample_posterior_proba` | `(n, D, K)` | Class probabilities under each sampled head |
| `predict_posterior_proba` | `(n, K)` | Monte Carlo average of the class probabilities |
| `sample_posterior_predictive` | `(n, D)` | Simulated outcomes in the original labels |

For draw $d$, **all rows share one sampled head**, even across batches.
Given that head, outcomes are sampled independently for each row.
To simulate a total over several rows, pass them in one call and sum within
each draw column. Sampling independently from the averaged probabilities
would discard this shared source of uncertainty. `predict_proba()`, `score()`
and `sample()` still use the original point estimate.

**Prior and likelihood.** `laplace=True` uses independent zero-mean Gaussian
priors with standard deviation `prior_scale=1.0` on all unconstrained head
parameters, including biases, raw gaps and any raw shape parameter. The
posterior uses the summed categorical log likelihood even if the encoder
was trained with `rps` or `cumulative_bce`. Rows with zero weight are left
out. The remaining weights are scaled to mean one and act as likelihood
powers, so scaling all weights by the same factor leaves the posterior
unchanged, and the data carry as much evidence as there are positive-weight
rows. If your weights count identical rows, repeat those rows instead. The
prior is separate from `weight_decay`.

**Diagnostics and parameter draws.** `bayes.posterior_` stores the joint
`mode` and `precision_cholesky`, the lower Cholesky factor of the Hessian
of the negative log posterior at that mode. Inspect `gradient_norm` (the
largest absolute gradient component), `n_iter` and `n_observations` (the
positive-weight training rows).
`bayes.posterior_.sample_parameters(n_draws=1000, seed=7)` returns a
float64 PyTorch tensor with one row per draw. The flattened parameters
follow `bayes.predictor_.model.head.named_parameters()` order.

**Accuracy and cost.** The Gaussian approximation is local and can miss
skewness or other modes. It excludes uncertainty in the encoder and in
the choice of head. Because the encoder was fitted to the same rows and is
treated as known, the intervals understate the total uncertainty; compare
them with held-out outcomes before relying on them. `LaplaceConfig`
defaults to `max_iter=250` for mode finding and `max_parameters=2048`
because the dense Hessian requires quadratic storage in the number of head
parameters. The fit raises an
error if the gradient remains too large or the Hessian is not positive
definite. A tie for the largest `s_concave` weight can make the likelihood
nondifferentiable. See the [mathematical description](models.md#bayesian-heads).

To add the approximation to an existing point fit, call
`predictor.fit_laplace(X_train, y_train)` on the original training rows,
including `sample_weight=` if used. This attaches the posterior to the
predictor. The method uses the rows you pass, so exclude validation and
test rows yourself. See also [the runnable example](../examples/train_bayesian.py).

## Linear models and statistical inference

With numeric predictors, no gates, `hidden_dims=()` and the default
`proportional_odds` head, the model is the classical ordered logit model,
$P(Y \le k \mid x) = \sigma(t_k - x^\top\beta)$. The network stores its weights
on the standardized features, so convert them to the scale of the raw inputs:

```python
model = OrdinalClassifier(classes=classes, hidden_dims=(), weight_decay=0.0,
                          epochs=2000, patience=200).fit(X_train, y_train)
net = model.predictor_.model
with torch.no_grad():
    w = net.head.score.weight.double().ravel()  # per standardized feature
    b = net.head.score.bias.double()
    mean, scale = net.feature_mean.double(), net.feature_scale.double()
    coef = w / scale                            # beta, per unit of each raw feature
    thresholds = net.cutpoints - b + (coef * mean).sum()  # t_1 < ... < t_{K-1}
print(coef.numpy().round(3), thresholds.numpy().round(3))
```

A positive coefficient shifts the distribution toward higher categories:
`exp(coef[j])` is the factor by which a one-unit increase in feature `j`
multiplies the odds $P(Y > k \mid x) / P(Y \le k \mid x)$, the same for every
$k$.

These are point estimates, and they differ from a textbook maximum-likelihood
fit in three ways. Set `weight_decay=0.0`, or the coefficients are shrunk
toward zero. Early stopping ends training at the epoch with the best validation
NLL, not at the maximum of the training likelihood. And the estimator trains
only on the rows it does not hold out. The package reports no standard errors,
confidence intervals, or tests; for inference on a linear model, use a
dedicated implementation such as
[`statsmodels.miscmodels.ordinal_model.OrderedModel`](https://www.statsmodels.org/stable/generated/statsmodels.miscmodels.ordinal_model.OrderedModel.html).

## Saving and loading

```python
from flexible_ordinal import load, save

save(result.predictor, "artifacts/ordinal.pt")  # or save(model.predictor_, ...)
restored = load("artifacts/ordinal.pt")
probabilities = restored.predict_proba(X_test)
```

Format 3 checkpoints preserve the network configuration, head, weights,
parameter dtype, numeric scaling and class order, including learned gates,
shortcut projections, batch normalization statistics, categorical vocabularies
and embedding tables. When a posterior is fitted, `save()` includes it,
so the restored predictor can make posterior predictions without refitting.
Supply the original feature columns in the same order when predicting. Save
any external preprocessing separately. Checkpoints omit optimizer state.

For the built-in MLP, `load(path)` rebuilds the network from its recorded
settings. A checkpoint of a [custom encoder](#using-a-custom-pytorch-encoder)
stores its weights and a description of its layers, but not its code: pass the
same template or factory to `load(path, encoder=...)`. `load()` checks the
layers against the checkpoint but cannot check the `forward` method, so keep
the encoder's code with your project; a change to the computation alters the
predictions even when every weight shape agrees. `save()` refuses a model whose
modules differ from those it was built with, such as one whose `feature_net`
was replaced after construction; pass `encoder=` when constructing it instead.

`load()` reads checkpoints with PyTorch's weights-only loader and restores them on
CPU. It also reads formats 1 (v0.1.0, migrated explicitly) and 2, which always
use the original SiLU network.

A fitted `OrdinalClassifier`, or a whole scikit-learn pipeline containing one,
can also be stored with `pickle` or `joblib`. Unlike `load()`, unpickling runs
code from the file, so unpickle only files you trust, and expect to need the
same package versions that wrote them. An estimator whose `encoder` is a lambda
or a nested function cannot be pickled; define such a factory at module level.

## Reproducibility

`seed` (`random_state` in the estimator) controls parameter initialization,
minibatch order, dropout and the estimator's held-out split. Training uses a local
random-number context, so it neither depends on nor changes the caller's global
PyTorch random state. Bitwise reproducibility is not guaranteed across PyTorch
versions or platforms; the example and benchmark scripts additionally fix
`torch.set_num_threads(1)`.

For a research comparison, record the realized splits, configuration,
preprocessing, history, budget status, predictions, and software versions
(`flexible_ordinal.__version__`, PyTorch, and NumPy).

## Custom training loops and encoders

`encoder=` keeps the package's training loop for dense 2D inputs. For other
batch formats, such as image tensors or variable-length sequences, you can
use a head directly in your own PyTorch training loop. `HEADS[name]` is the
head's class. It takes features of shape `(batch, in_features)` and returns
normalized category log probabilities of shape `(batch, n_classes)`, and every
loss in `LOSSES` takes those log probabilities with integer targets indexed
from zero in the `classes` order, plus optional row weights:
`loss(log_p, y_ranks, sample_weight=None)`.

```python
from torch import nn

from flexible_ordinal import HEADS, LOSSES, score_predictions

encoder = nn.Sequential(nn.Linear(4, 64), nn.ReLU(), nn.Dropout(0.1), nn.Linear(64, 16))
network = nn.Sequential(encoder, HEADS["log_concave"](in_features=16, n_classes=4))

inputs = torch.as_tensor(X_train, dtype=torch.float32)
targets = torch.as_tensor([classes.index(label) for label in y_train])
optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)
for _ in range(200):
    optimizer.zero_grad()
    LOSSES["nll"](network(inputs), targets).backward()
    optimizer.step()

network.eval()
with torch.no_grad():
    log_p = network(torch.as_tensor(X_test, dtype=torch.float32)).double().numpy()
print(score_predictions(log_p, y_test, classes=classes))
```

When you assemble the head and encoder yourself, you control the loop,
early stopping, preprocessing and serialization. Use `score_predictions` and
`calibration` to evaluate the resulting log probabilities and
`torch.save(network.state_dict(), path)` to store the weights.
[The custom loop example](../examples/custom_loop.py) applies this to a
convolutional network on image batches, with minibatches and early stopping.

`OrdinalModel` is the built-in network as a standard `torch.nn.Module`, for a
custom training loop with the built-in architecture:

```python
from flexible_ordinal import OrdinalModel, Predictor

model = OrdinalModel(n_features=4, n_classes=4, hidden_dims=(16,), head="continuation")
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
for _ in range(50):
    optimizer.zero_grad()
    LOSSES["nll"](model(torch.as_tensor(X_train)), targets).backward()
    optimizer.step()

predictor = Predictor(model, classes)
print(predictor.predict_proba(X_test[:3]))
```

A freshly constructed `OrdinalModel` applies identity scaling and starts from
a random score. `fit()` sets its `feature_mean` and `feature_scale` buffers from
the numeric training columns, and starts a proportional-odds head at the
training category frequencies.
In a custom loop, `OrdinalModel(..., embeddings={1: (3, 4)}, feature_gates=[1])`
expects column 1 to contain integer codes 0, 1 or 2 for three known levels and
reserves code 3 for unknowns. The embedding width is four. Manage this coding
yourself when calling the PyTorch module directly. Call `model.train()` before
optimization and `model.eval()` before validation to switch dropout and batch
normalization to the correct modes.

The `proportional_odds` and `softmax` heads return log probabilities in the
parameter dtype (float32 by default), while the other heads return float64.
