"""A scikit-learn-style estimator built on `fit`, `select_head`, and `Predictor`.

`OrdinalClassifier` follows scikit-learn's estimator conventions without
depending on scikit-learn: constructor arguments are stored unchanged and
checked in `fit`, `fit` returns the estimator, fitted attributes end in an
underscore, and `get_params` and `set_params` let `clone`, `Pipeline`, and
`GridSearchCV` treat it like any scikit-learn estimator. When scikit-learn is
installed it recognizes the estimator as a classifier, so cross-validation
stratifies by category.
"""

from __future__ import annotations

import functools
import inspect
import numbers
import warnings
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal

import numpy as np
import torch
from numpy.typing import ArrayLike

from ._encoder import Encoder
from .data import Label, class_order, feature_matrix, feature_names, features, labels, weights
from .datasets import stratified_split
from .evaluate import score_predictions
from .heads import HEADS
from .laplace import HeadPosterior, LaplaceConfig
from .predict import Predictor
from .selection import select_head
from .train import DEFAULT_BATCH_SIZE, StopReason, fit


class NotFittedError(ValueError, AttributeError):
    """A prediction method was called before `fit`.

    Like scikit-learn's exception of the same name, it is both a ValueError and
    an AttributeError.
    """


class ConvergenceWarning(UserWarning):
    """Training reached the epoch limit before early stopping ended it.

    Validation NLL was still improving within the last `patience` epochs, so a
    larger `epochs` may give a different fit and, among several heads, a
    different choice. When scikit-learn is installed, the warning also derives
    from ``sklearn.exceptions.ConvergenceWarning``, so its filters apply.
    """


class OrdinalClassifier:
    """Neural ordinal regression with a scikit-learn-style interface.

    ``OrdinalClassifier(...).fit(X, y)`` holds out a stratified share of the rows
    to choose the training epoch (and the head, if several are candidates), then
    predicts labels, probabilities, cumulative probabilities, or expected values
    for new rows. The lower-level `fit` function gives the same models with an
    explicit validation split.

    Parameters
    ----------
    head : str or sequence of str, default "proportional_odds"
        The probability model; see `HEADS`. ``"auto"`` fits every head and keeps
        the one with the lowest validation NLL, and a sequence of names chooses
        among those heads only.
    loss : {"nll", "cumulative_bce", "rps"}, default "nll"
        Training objective. Epochs and heads are always chosen by validation NLL.
    laplace : bool or LaplaceConfig, default False
        Fit a Laplace approximation to the selected head's posterior, conditional
        on its frozen encoder. Uses the training rows and categorical likelihood
        for every training objective. Existing point predictions stay unchanged.
    classes : sequence of str or int, optional
        All categories, from lowest to highest. Without it, integer labels are
        ordered numerically and an ordered pandas Categorical by its categories;
        any other labels need an explicit order.
    encoder : torch.nn.Module or callable, optional
        Replace the MLP with a module template or a factory accepting the input
        width after embeddings. Each candidate trains its own copy or fresh
        factory result. The output must be a floating matrix with one row per input.
    hidden_dims : int or sequence of int, default (32, 32)
        Per-layer widths, or one width to repeat. An empty tuple skips hidden layers.
    n_layers : int, optional
        Repeat a single hidden width this many times. With no width specified, use 32.
    normalization : {"layernorm", "batchnorm"} or None, default None
        Normalization after each hidden linear layer, before activation.
    activation : str, default "silu"
        Hidden activation, e.g. "relu", "gelu", "tanh" or "silu".
    dropout : float, default 0.0
        Probability of dropout after each hidden activation during training.
    residual : bool, default False
        Add a shortcut around each hidden layer. A learned bias-free linear
        projection matches widths when they differ.
    feature_gates : bool or sequence of int or str, default False
        Learn one sigmoid multiplier for each selected input column, or all if True.
    categorical_features : mapping of int or str to int, optional
        Map column positions or DataFrame names to embedding widths. Each vocabulary
        is learned from the training rows. Unseen levels get zero vectors.
    head_options : mapping, optional
        Keyword arguments for the head's constructor.
    frequency_init : bool, default True
        Start the proportional-odds and adjacent-category heads at the training
        category frequencies, so the initial model predicts the marginal
        distribution for every row. False keeps PyTorch's random score layer.
        Other heads ignore it.
    epochs : int, default 200
        Maximum number of passes over the training rows.
    batch_size : int, default 128
        Minibatch size.
    learning_rate : float, default 1e-3
        Optimizer step size.
    weight_decay : float, default 1e-4
        Weight decay on the network weights; see `fit`.
    optimizer : str or optimizer class, default "adam"
        "adam", "adamw", "sgd", or "rmsprop" (see `OPTIMIZERS`), or a
        ``torch.optim.Optimizer`` class such as ``torch.optim.NAdam``.
    optimizer_options : mapping, optional
        Further optimizer arguments, such as ``{"momentum": 0.9}`` for SGD.
    patience : int, default 20
        Stop after this many epochs without a validation-NLL improvement
        larger than `min_delta`.
    min_delta : float, default 1e-4
        Improvement, in nats, that resets the patience counter.
    standardize : bool, default True
        Center and scale numeric features with training-row statistics inside the model.
    validation_fraction : float, default 0.2
        Share of the rows held out, stratified by category, for epoch and head
        selection. Ignored when `fit` receives `X_val` and `y_val`.
    random_state : int or None, default 0
        Seeds the validation split, initialization, dropout and minibatch order. None
        draws a new seed for every fit.
    verbose : int, default 0
        Print progress every `verbose` epochs; 0 prints nothing.

    Attributes
    ----------
    classes_ : ndarray of shape (n_classes,)
        Category labels from lowest to highest; probability columns follow them.
    n_features_in_ : int
        Number of features seen during `fit`.
    feature_names_in_ : ndarray of shape (n_features_in_,)
        Column names seen during `fit`. Defined only when `X` had string column
        names, as a pandas DataFrame does.
    head_ : str
        The fitted head; with several candidates, the selected one.
    head_scores_ : dict of str to float
        Validation NLL of each candidate head at its selected epoch.
    head_results_ : dict of str to dict
        Training status of every candidate head, including those not selected:
        ``valid_nll``, ``best_epoch``, ``epochs_run``, and ``stop_reason``. A
        ``"max_epochs"`` stop means validation NLL was still improving when the
        epoch limit ended training; `fit` then issues a `ConvergenceWarning`.
    encoder_ : torch.nn.Module
        Selected feature network, including any trained custom module.
    posterior_ : HeadPosterior or None
        Approximate posterior of the selected head, or None if disabled.
    predictor_ : Predictor
        The fitted model, for `save`, `evaluate`, and `calibration`.
    history_ : list of dict
        Per-epoch training record of the fitted head, as in `FitResult`.
    best_epoch_ : int
        The epoch whose parameters were kept (1-based).
    n_iter_ : int
        Number of epochs run for the fitted head.
    stop_reason_ : {"patience", "max_epochs"}
        Whether early stopping or the epoch budget ended training.

    Examples
    --------
    >>> model = OrdinalClassifier(head="auto").fit(X_train, y_train)  # doctest: +SKIP
    >>> model.predict_proba(X_test)  # doctest: +SKIP
    """

    # scikit-learn before 1.6 reads the estimator type here; later versions call
    # __sklearn_tags__.
    _estimator_type = "classifier"

    def __init__(
        self,
        *,
        head: str | Sequence[str] = "proportional_odds",
        loss: str = "nll",
        laplace: bool | LaplaceConfig = False,
        classes: Sequence[Label] | None = None,
        encoder: Encoder | None = None,
        hidden_dims: Sequence[int] | int = (32, 32),
        n_layers: int | None = None,
        normalization: str | None = None,
        activation: str = "silu",
        dropout: float = 0.0,
        residual: bool = False,
        feature_gates: bool | Sequence[int | str] = False,
        categorical_features: Mapping[int | str, int] | None = None,
        head_options: Mapping[str, Any] | None = None,
        frequency_init: bool = True,
        epochs: int = 200,
        batch_size: int = DEFAULT_BATCH_SIZE,
        learning_rate: float = 1e-3,
        weight_decay: float = 1e-4,
        optimizer: str | Callable[..., torch.optim.Optimizer] = "adam",
        optimizer_options: Mapping[str, Any] | None = None,
        patience: int = 20,
        min_delta: float = 1e-4,
        validation_fraction: float = 0.2,
        standardize: bool = True,
        random_state: int | None = 0,
        verbose: int = 0,
    ) -> None:
        # Stored unchanged, as scikit-learn's clone requires; checked in fit.
        self.head = head
        self.loss = loss
        self.laplace = laplace
        self.classes = classes
        self.encoder = encoder
        self.hidden_dims = hidden_dims
        self.n_layers = n_layers
        self.normalization = normalization
        self.activation = activation
        self.dropout = dropout
        self.residual = residual
        self.feature_gates = feature_gates
        self.categorical_features = categorical_features
        self.head_options = head_options
        self.frequency_init = frequency_init
        self.epochs = epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.optimizer = optimizer
        self.optimizer_options = optimizer_options
        self.patience = patience
        self.min_delta = min_delta
        self.validation_fraction = validation_fraction
        self.standardize = standardize
        self.random_state = random_state
        self.verbose = verbose

    # Fitted attributes, declared for type checkers; fit sets them.
    classes_: np.ndarray
    n_features_in_: int
    feature_names_in_: np.ndarray
    head_: str
    head_scores_: dict[str, float]
    head_results_: dict[str, dict[str, Any]]
    predictor_: Predictor
    history_: list[dict[str, float]]
    best_epoch_: int
    n_iter_: int
    stop_reason_: StopReason

    # -- scikit-learn estimator protocol ---------------------------------------

    @classmethod
    def _parameter_names(cls) -> list[str]:
        signature = inspect.signature(cls.__init__)
        return [name for name in signature.parameters if name != "self"]

    def get_params(self, deep: bool = True) -> dict[str, Any]:
        """Constructor parameters by name; `deep` is accepted for compatibility."""
        return {name: getattr(self, name) for name in self._parameter_names()}

    def set_params(self, **params: Any) -> OrdinalClassifier:
        """Set constructor parameters by name and return the estimator."""
        valid = self._parameter_names()
        for name, value in params.items():
            if name not in valid:
                raise ValueError(
                    f"Invalid parameter {name!r} for {type(self).__name__}; "
                    f"valid parameters are {valid}."
                )
            setattr(self, name, value)
        return self

    def __repr__(self) -> str:
        defaults = inspect.signature(type(self).__init__).parameters
        changed = [
            f"{name}={value!r}"
            for name, value in self.get_params().items()
            if _differs(value, defaults[name].default)
        ]
        return f"{type(self).__name__}({', '.join(changed)})"

    def __sklearn_is_fitted__(self) -> bool:
        return hasattr(self, "predictor_")

    def __sklearn_tags__(self) -> Any:
        """Estimator tags for scikit-learn 1.6 and later, which alone calls this."""
        from sklearn.utils import ClassifierTags, InputTags, Tags, TargetTags

        return Tags(
            estimator_type="classifier",
            target_tags=TargetTags(required=True),
            # scikit-learn's generic checks label unordered clusters 0, 1, 2; an
            # ordinal model of such labels is misspecified, so accuracy can fall
            # below the threshold those checks set for general classifiers.
            classifier_tags=ClassifierTags(poor_score=True),
            input_tags=InputTags(),
        )

    # -- fitting ---------------------------------------------------------------

    def fit(
        self,
        X: ArrayLike,
        y: ArrayLike,
        sample_weight: ArrayLike | None = None,
        *,
        X_val: ArrayLike | None = None,
        y_val: ArrayLike | None = None,
        sample_weight_val: ArrayLike | None = None,
    ) -> OrdinalClassifier:
        """Fit the model and return the estimator.

        Parameters
        ----------
        X : array-like of shape (n_rows, n_features)
            Numeric features and any declared categorical columns. Impute
            missing values before fitting.
        y : array-like of shape (n_rows,)
            Category labels.
        sample_weight : array-like of shape (n_rows,), optional
            Nonnegative row weights; see `fit`. When the estimator holds out
            validation rows, their weights also weight the validation NLL.
        X_val, y_val : array-like, optional
            Explicit validation rows. When given, every row of `X` trains the
            model and `validation_fraction` is ignored.
        sample_weight_val : array-like of shape (n_val_rows,), optional
            Weights for the explicit validation rows.
        """
        if y is None:
            raise ValueError(
                f"{type(self).__name__} requires y to be passed, but the target y is None."
            )
        if (X_val is None) != (y_val is None):
            raise ValueError("Pass X_val and y_val together.")
        names = feature_names(X)
        # Retain named columns and raw levels through splitting. Only the inner
        # training rows may define the vocabulary of the fitted predictor.
        X_array = (
            feature_matrix(X, "X", mixed=True)
            if self.categorical_features is not None
            else features(X).numpy()
        )
        y_array = _target_vector(y)
        classes = _infer_classes(y, y_array) if self.classes is None else class_order(self.classes)
        labels(y_array, classes, len(X_array), name="y")
        candidates = _candidate_heads(self.head)
        seed = _seed(self.random_state)

        if X_val is None:
            if sample_weight_val is not None:
                raise ValueError("sample_weight_val applies only to explicit X_val and y_val.")
            fraction = self.validation_fraction
            if not (isinstance(fraction, numbers.Real) and 0 < fraction < 1):
                raise ValueError(f"validation_fraction must be in (0, 1); got {fraction!r}.")
            train_rows, valid_rows = stratified_split(
                y_array, classes, (1 - fraction, fraction), seed=seed
            )
            rows = X.iloc if names is not None and hasattr(X, "iloc") else X_array
            X_train, y_train = rows[train_rows], y_array[train_rows]
            X_valid, y_valid = rows[valid_rows], y_array[valid_rows]
            w_train = w_valid = None
            if sample_weight is not None:
                w = weights(sample_weight, len(X_array)).numpy()
                w_train, w_valid = w[train_rows], w[valid_rows]
        else:
            self._check_feature_names(X_val, names)
            X_valid = X_val
            y_valid = _target_vector(y_val)
            X_train, y_train = X, y_array
            w_train, w_valid = sample_weight, sample_weight_val

        options: dict[str, Any] = {
            "classes": classes,
            "loss": self.loss,
            "laplace": self.laplace,
            "head_options": self.head_options,
            "frequency_init": self.frequency_init,
            "encoder": self.encoder,
            "hidden_dims": self.hidden_dims,
            "n_layers": self.n_layers,
            "normalization": self.normalization,
            "activation": self.activation,
            "dropout": self.dropout,
            "residual": self.residual,
            "feature_gates": self.feature_gates,
            "categorical_features": self.categorical_features,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "optimizer": self.optimizer,
            "optimizer_options": self.optimizer_options,
            "patience": self.patience,
            "min_delta": self.min_delta,
            "seed": seed,
            "standardize": self.standardize,
            "sample_weight": w_train,
            "sample_weight_valid": w_valid,
            "verbose": self.verbose,
        }
        if len(candidates) == 1:
            result = fit(X_train, y_train, X_valid, y_valid, head=candidates[0], **options)
            results = {result.head: result}
        else:
            selection = select_head(X_train, y_train, X_valid, y_valid, heads=candidates, **options)
            result, results = selection.best, selection.results
        summaries: dict[str, dict[str, Any]] = {
            head: {
                "valid_nll": candidate.history[candidate.best_epoch - 1]["valid_nll"],
                "best_epoch": candidate.best_epoch,
                "epochs_run": candidate.epochs_run,
                "stop_reason": candidate.stop_reason,
            }
            for head, candidate in results.items()
        }
        capped = [
            head for head, summary in summaries.items() if summary["stop_reason"] == "max_epochs"
        ]
        if capped:
            choice = " and the choice among heads" if len(summaries) > 1 else ""
            warnings.warn(
                f"Training of {', '.join(capped)} reached the epoch limit (epochs={self.epochs}) "
                f"while validation NLL was still improving; the fit{choice} may change with a "
                "larger epochs. See head_results_.",
                _convergence_warning_type(),
                stacklevel=2,
            )

        self.classes_ = np.asarray(classes)
        self.n_features_in_ = result.predictor.model.n_features
        if names is not None:
            self.feature_names_in_ = np.asarray(names, dtype=object)
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_
        self.head_ = result.head
        self.head_scores_ = {head: summary["valid_nll"] for head, summary in summaries.items()}
        self.head_results_ = summaries
        self.predictor_ = result.predictor
        self.history_ = result.history
        self.best_epoch_ = result.best_epoch
        self.n_iter_ = result.epochs_run
        self.stop_reason_ = result.stop_reason
        return self

    @property
    def encoder_(self) -> torch.nn.Module:
        """The fitted feature module of the selected head."""
        return self.predictor_.model.feature_net

    @property
    def posterior_(self) -> HeadPosterior | None:
        """Approximate head posterior conditional on the fitted encoder, if enabled."""
        return self.predictor_.posterior

    # -- prediction ------------------------------------------------------------

    def predict(self, X: ArrayLike, rule: Literal["mode", "median"] = "mode") -> np.ndarray:
        """Predicted labels. The mode minimizes 0-1 loss; the median, absolute rank error."""
        predictor, rows = self._validated(X)
        return predictor.predict(rows, rule)

    def predict_proba(self, X: ArrayLike) -> np.ndarray:
        """Category probabilities, shape (n_rows, n_classes); columns follow `classes_`."""
        predictor, rows = self._validated(X)
        return predictor.predict_proba(rows)

    def predict_log_proba(self, X: ArrayLike) -> np.ndarray:
        """Category log probabilities, shape (n_rows, n_classes)."""
        predictor, rows = self._validated(X)
        return predictor.predict_log_proba(rows)

    def predict_cdf(self, X: ArrayLike) -> np.ndarray:
        """Cumulative probabilities P(Y <= classes_[k]), shape (n_rows, n_classes - 1)."""
        predictor, rows = self._validated(X)
        return predictor.predict_cdf(rows)

    def predict_expected(self, X: ArrayLike, scores: ArrayLike | None = None) -> np.ndarray:
        """Expected value of numeric category scores; see `Predictor.predict_expected`."""
        predictor, rows = self._validated(X)
        return predictor.predict_expected(rows, scores)

    def sample(self, X: ArrayLike, n_draws: int = 1, seed: int | None = None) -> np.ndarray:
        """Outcome draws at the fitted parameters, shape (n_rows, n_draws)."""
        predictor, rows = self._validated(X)
        return predictor.sample(rows, n_draws, seed)

    def sample_posterior_predictive(
        self,
        X: ArrayLike,
        n_draws: int = 1000,
        seed: int | None = None,
        batch_size: int = 1024,
    ) -> np.ndarray:
        """Draw labels from the posterior predictive, shape (n_rows, n_draws).

        Each column uses one sampled head shared across rows, with independent
        outcome draws conditional on that head. Requires a fitted posterior.
        """
        predictor, rows = self._validated(X)
        return predictor.sample_posterior_predictive(
            rows, n_draws=n_draws, seed=seed, batch_size=batch_size
        )

    def sample_posterior_proba(
        self,
        X: ArrayLike,
        n_draws: int = 1000,
        seed: int | None = None,
        batch_size: int = 1024,
    ) -> np.ndarray:
        """Draw class probabilities, shape (n_rows, n_draws, n_classes).

        Each draw uses one head across all rows. The final axis follows
        `classes_`. Requires a fitted posterior.
        """
        predictor, rows = self._validated(X)
        return predictor.sample_posterior_proba(
            rows, n_draws=n_draws, seed=seed, batch_size=batch_size
        )

    def predict_posterior_proba(
        self,
        X: ArrayLike,
        n_draws: int = 1000,
        seed: int | None = None,
        batch_size: int = 1024,
    ) -> np.ndarray:
        """Average probabilities over sampled heads, shape (n_rows, n_classes).

        A Monte Carlo estimate: pass `seed` for repeatable values and increase
        `n_draws` for precision. Columns follow `classes_`. Requires a fitted
        posterior.
        """
        predictor, rows = self._validated(X)
        return predictor.predict_posterior_proba(
            rows, n_draws=n_draws, seed=seed, batch_size=batch_size
        )

    def score(self, X: ArrayLike, y: ArrayLike, sample_weight: ArrayLike | None = None) -> float:
        """Mean log-likelihood of the observed categories; higher is better.

        This is the negative of the NLL that `evaluate` reports, so tools that
        maximize `score`, such as `GridSearchCV` and `cross_val_score`, select by
        the same proper scoring rule as `fit`. Unlike most scikit-learn
        classifiers, it is not accuracy; pass ``scoring="accuracy"`` for that.
        """
        predictor, rows = self._validated(X)
        log_p = predictor.predict_log_proba(rows)
        ranks = labels(_target_vector(y), predictor.classes, len(log_p)).numpy()
        log_likelihood = log_p[np.arange(len(ranks)), ranks]
        if sample_weight is None:
            return float(log_likelihood.mean())
        row_weights = weights(sample_weight, len(ranks)).numpy()
        return float(np.average(log_likelihood, weights=row_weights))

    def _validated(self, X: ArrayLike) -> tuple[Predictor, ArrayLike]:
        """Check the original column order before using the fitted predictor."""
        if not hasattr(self, "predictor_"):
            raise _not_fitted_error_type()(
                f"This {type(self).__name__} is not fitted yet; call fit before predicting."
            )
        self._check_feature_names(X, getattr(self, "feature_names_in_", None))
        if self.predictor_.categories is not None:
            return self.predictor_, X
        rows = features(X, name="X").numpy()
        if rows.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {rows.shape[1]} features, but {type(self).__name__} is expecting "
                f"{self.n_features_in_} features as input."
            )
        return self.predictor_, rows

    @staticmethod
    def _check_feature_names(X: ArrayLike, expected: np.ndarray | tuple[str, ...] | None) -> None:
        names = feature_names(X)
        if expected is not None and names is not None and not np.array_equal(names, expected):
            raise ValueError(
                "The feature names differ from those seen in fit; pass the same "
                f"columns in the same order. Expected {list(expected)}, got {list(names)}."
            )


def _target_vector(y: Any) -> np.ndarray:
    """Labels as a 1-D array, normalized as scikit-learn classifiers normalize them.

    A column vector is flattened with a warning. Integers stored as objects, and
    floats that are all whole numbers (as pandas makes of an integer column that
    once held a missing value), become integer labels.
    """
    values = np.asarray(y)
    if values.ndim == 2 and values.shape[1] == 1:
        warnings.warn(
            "A column-vector y was passed when a 1d array was expected; "
            "it was flattened with ravel().",
            _data_conversion_warning(),
            stacklevel=3,
        )
        values = values.ravel()
    if values.dtype.kind == "O" and all(
        isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))
        for value in values.tolist()
    ):
        values = values.astype(np.int64)
    if values.dtype.kind == "f":
        if not np.isfinite(values).all():
            raise ValueError("y contains NaN or inf; drop or impute rows with missing labels.")
        if (values == np.round(values)).all():
            values = values.astype(np.int64)
    return values


def _infer_classes(y: Any, values: np.ndarray) -> tuple[Label, ...]:
    """The category order implied by the labels themselves, if there is one.

    `y` is the labels as passed, which may carry an ordered pandas dtype;
    `values` is the same labels as a 1-D array.
    """
    dtype = getattr(y, "dtype", None)
    categories = getattr(dtype, "categories", None)
    if getattr(dtype, "ordered", False) and categories is not None:  # ordered pandas Categorical
        return class_order(list(categories))
    if values.dtype.kind == "f":
        raise ValueError(
            "y contains continuous (floating-point) values; ordinal labels must be integers "
            "or strings. If the values are whole numbers, convert them with y.astype(int)."
        )
    if values.dtype.kind in "iu":
        observed = np.unique(values)
        if len(observed) < 2:
            raise ValueError(
                f"y has only one class ({observed.tolist()!r}); ordinal regression needs at "
                "least two."
            )
        return class_order(observed)
    raise ValueError(
        "The category order is unknown; pass classes=(lowest, ..., highest). "
        "Only integer labels and ordered pandas Categoricals are ordered without it."
    )


def _data_conversion_warning() -> type[Warning]:
    """scikit-learn's DataConversionWarning when installed, so its filters apply."""
    try:
        from sklearn.exceptions import DataConversionWarning
    except ModuleNotFoundError:
        return UserWarning
    return DataConversionWarning


@functools.cache
def _not_fitted_error_type() -> type[NotFittedError]:
    """NotFittedError, also deriving from scikit-learn's exception when it is installed.

    Built on first use, so importing this module never imports scikit-learn, while
    code that catches ``sklearn.exceptions.NotFittedError`` still catches ours.
    """
    try:
        from sklearn.exceptions import NotFittedError as SklearnNotFittedError
    except ModuleNotFoundError:
        return NotFittedError
    return type(
        "NotFittedError",
        (NotFittedError, SklearnNotFittedError),
        {"__module__": __name__, "__doc__": NotFittedError.__doc__},
    )


@functools.cache
def _convergence_warning_type() -> type[ConvergenceWarning]:
    """ConvergenceWarning, also deriving from scikit-learn's when it is installed."""
    try:
        from sklearn.exceptions import ConvergenceWarning as SklearnConvergenceWarning
    except ModuleNotFoundError:
        return ConvergenceWarning
    return type(
        "ConvergenceWarning",
        (ConvergenceWarning, SklearnConvergenceWarning),
        {"__module__": __name__, "__doc__": ConvergenceWarning.__doc__},
    )


_SCORER_SIGNS = {"nll": -1.0, "rps": -1.0, "accuracy": 1.0, "rank_mae": -1.0}


class _OrdinalScorer:
    """A picklable scikit-learn scorer; see `ordinal_scorer`."""

    def __init__(self, metric: str) -> None:
        self.metric = metric

    def __call__(self, estimator: Any, X: ArrayLike, y: ArrayLike) -> float:
        log_p = estimator.predict_log_proba(X)
        scores = score_predictions(log_p, _target_vector(y), classes=estimator.classes_)
        return _SCORER_SIGNS[self.metric] * scores[self.metric]

    def __repr__(self) -> str:
        return f"ordinal_scorer({self.metric!r})"


def ordinal_scorer(metric: str = "nll") -> Callable[[Any, ArrayLike, ArrayLike], float]:
    """A scikit-learn scorer that reads probability columns in the category order.

    scikit-learn's probability metrics, such as ``scoring="neg_log_loss"``,
    assume that probability columns follow the sorted labels. An
    `OrdinalClassifier`'s columns follow its category order (`classes_`), so
    for string labels whose order is not alphabetical those scorers pair
    probabilities with the wrong categories. This scorer pairs them by
    `classes_`, and works for a Pipeline that ends in the estimator.

    Parameters
    ----------
    metric : {"nll", "rps", "accuracy", "rank_mae"}, default "nll"
        A metric of `evaluate`. Scores follow scikit-learn's convention that
        higher is better, so the losses are negated: "nll" returns the mean
        log-likelihood, the same as `OrdinalClassifier.score`.

    Examples
    --------
    >>> scoring = {"log_likelihood": ordinal_scorer("nll"), "rps": ordinal_scorer("rps")}
    >>> GridSearchCV(model, grid, scoring=scoring, refit="log_likelihood")  # doctest: +SKIP
    """
    if metric not in _SCORER_SIGNS:
        raise ValueError(f"Unknown metric {metric!r}; choose from {sorted(_SCORER_SIGNS)}.")
    return _OrdinalScorer(metric)


def _candidate_heads(head: str | Sequence[str]) -> tuple[str, ...]:
    if isinstance(head, str):
        return tuple(HEADS) if head == "auto" else (head,)
    names = tuple(head)
    if not names:
        raise ValueError("head must name at least one head.")
    return names


def _seed(random_state: int | None) -> int:
    if random_state is None:
        return int(np.random.default_rng().integers(2**31 - 1))
    if (
        isinstance(random_state, numbers.Integral)
        and not isinstance(random_state, bool)
        and random_state >= 0
    ):
        return int(random_state)
    raise ValueError(f"random_state must be a nonnegative integer or None; got {random_state!r}.")


def _differs(value: Any, default: Any) -> bool:
    """Whether a parameter differs from its default, for the repr."""
    if value is default:
        return False
    try:
        return bool(value != default)
    except (TypeError, ValueError):  # for example, arrays compare elementwise
        return True
