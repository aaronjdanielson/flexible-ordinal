"""One CPU training loop, shared by every head and objective.

The training objective is selectable; checkpoint selection stays on validation
NLL so that heads and losses remain comparable on the same probability score.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
import torch
from numpy.typing import ArrayLike
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from .data import Label, class_order, features, labels, weights
from .losses import Loss, make_loss
from .losses import nll as nll_loss
from .losses import rps as rps_loss
from .model import OrdinalModel
from .predict import Predictor

StopReason = Literal["patience", "max_epochs"]

OPTIMIZERS: Mapping[str, type[torch.optim.Optimizer]] = MappingProxyType(
    {
        "adam": torch.optim.Adam,
        "adamw": torch.optim.AdamW,
        "sgd": torch.optim.SGD,
        "rmsprop": torch.optim.RMSprop,
    }
)
"""Optimizers that `fit` accepts by name. Any other ``torch.optim`` class also works."""


@dataclass
class FitResult:
    """What `fit` returns: the selected model and the record of how it was chosen.

    Attributes
    ----------
    predictor : Predictor
        The model restored to the epoch with the lowest validation NLL.
    history : list of dict
        One record per executed epoch with keys ``epoch``, ``train_objective``,
        ``train_nll``, ``valid_nll`` and ``valid_rps``.
    best_epoch : int
        The epoch whose parameters `predictor` holds (1-based).
    head, loss : str
        The probability head and training objective used.
    stop_reason : {"patience", "max_epochs"}
        ``"patience"`` if early stopping ended training, ``"max_epochs"`` if the
        epoch budget ran out first. A budget-limited run may not have converged.
    """

    predictor: Predictor
    history: list[dict[str, float]]
    best_epoch: int
    head: str = "proportional_odds"
    loss: str = "nll"
    stop_reason: StopReason = "max_epochs"

    @property
    def epochs_run(self) -> int:
        """Number of epochs executed, which can exceed `best_epoch`."""
        return len(self.history)


def fit(
    X_train: ArrayLike,
    y_train: ArrayLike,
    X_valid: ArrayLike,
    y_valid: ArrayLike,
    *,
    classes: Sequence[Label],
    head: str = "proportional_odds",
    loss: str = "nll",
    head_options: Mapping[str, Any] | None = None,
    hidden_dims: Sequence[int] = (32, 32),
    epochs: int = 200,
    batch_size: int = 128,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    optimizer: str | Callable[..., torch.optim.Optimizer] = "adam",
    optimizer_options: Mapping[str, Any] | None = None,
    patience: int = 20,
    min_delta: float = 1e-4,
    seed: int = 0,
    standardize: bool = True,
    sample_weight: ArrayLike | None = None,
    sample_weight_valid: ArrayLike | None = None,
    verbose: int = 0,
) -> FitResult:
    """Fit a fresh model and restore the lowest-validation-NLL checkpoint.

    head selects the probability parameterization and loss the training objective;
    the defaults are the proportional-odds model trained with categorical NLL.
    Checkpoint selection always uses validation NLL, including when training
    optimizes cumulative_bce or rps, so that fits stay comparable.

    Validation rows select the epoch only; keep test rows outside this call.
    This is point estimation: there is no posterior and no burn-in.

    Parameters
    ----------
    X_train, X_valid : array-like of shape (n_rows, n_features)
        Finite numeric features with the same columns in the same order.
        Impute and encode beforehand, fitting any such transform on training rows.
    y_train, y_valid : array-like of shape (n_rows,)
        Category labels drawn from `classes`. Every category must occur in
        ``y_train``; ``y_valid`` may cover a subset.
    classes : sequence of str or int
        All categories, listed from lowest to highest. Only their order is used,
        never their numeric spacing.
    head : str, default "proportional_odds"
        Probability model: "proportional_odds", "cumulative", "continuation",
        "adjacent", "log_concave", "s_concave", or "softmax"; see `HEADS`.
    loss : {"nll", "cumulative_bce", "rps"}
        Training objective; see `LOSSES`.
    head_options : mapping, optional
        Keyword arguments for the head's constructor. No current head takes any.
    hidden_dims : sequence of int, default (32, 32)
        Widths of the shared SiLU feature network; ``()`` gives a linear model.
    epochs : int, default 200
        Maximum number of passes over the training rows.
    batch_size : int, default 128
        Minibatch size for optimization and for scoring whole splits.
    learning_rate : float, default 1e-3
        Optimizer step size.
    weight_decay : float, default 1e-4
        Weight decay on the network weights, excluding input-independent head
        parameters (proportional-odds cutpoint gaps, adjacent-category
        intercepts, the s-concave shape). It is the optimizer's own
        ``weight_decay``: an L2 penalty for "adam", "sgd" and "rmsprop", and
        decoupled decay for "adamw".
    optimizer : str or optimizer class, default "adam"
        A name from `OPTIMIZERS` ("adam", "adamw", "sgd", "rmsprop"), or any
        ``torch.optim.Optimizer`` subclass, or a callable that builds one, called
        as ``optimizer(param_groups, lr=learning_rate, **optimizer_options)``.
        One without a ``weight_decay`` option, such as Rprop, needs
        ``weight_decay=0``. LBFGS, which needs a closure at every step, is not
        supported.
    optimizer_options : mapping, optional
        Further constructor arguments, for example ``{"momentum": 0.9}`` for
        SGD or ``{"betas": (0.9, 0.99)}`` for Adam. Set the step size and
        weight decay with `learning_rate` and `weight_decay`, not here.
    patience : int, default 20
        Stop after this many consecutive epochs without a validation-NLL
        improvement larger than `min_delta`.
    min_delta : float, default 1e-4
        Improvement, in nats, needed to reset the patience counter. Smaller
        improvements still update the returned checkpoint.
    seed : int, default 0
        Seeds initialization and minibatch order without touching the caller's
        global torch RNG.
    standardize : bool, default True
        Center and scale features with training-row means and population
        standard deviations (constant columns get scale one). Set False when an
        external pipeline already scales the inputs.
    sample_weight : array-like of shape (n_train_rows,), optional
        Nonnegative weights for the training rows, such as survey weights. The
        training objective becomes the weighted mean ``sum(w * loss) / sum(w)``
        over the training rows: each minibatch contributes
        ``sum(w_i * loss_i) / (batch rows * mean(w))``, with the mean taken over
        all training rows, whose expectation over a uniformly drawn minibatch is
        that weighted mean. The reported training scores are weighted means over
        all training rows. Minibatches whose rows all have zero weight are
        skipped, with no optimizer step. Feature standardization stays
        unweighted. Every category needs a positive total weight.
    sample_weight_valid : array-like of shape (n_valid_rows,), optional
        Nonnegative weights for the validation rows. Checkpoint selection and
        early stopping then use the weighted validation NLL.
    verbose : int, default 0
        Print the training objective and validation NLL every `verbose` epochs,
        and a summary at the end; 0 prints nothing.

    Returns
    -------
    FitResult
        The selected predictor, per-epoch history, best epoch and stop reason.

    Raises
    ------
    ValueError
        Invalid hyperparameters, inputs or labels, or a category absent from
        the training rows.
    FloatingPointError
        A nonfinite loss during training.
    """
    if min(epochs, batch_size, patience) < 1:
        raise ValueError("epochs, batch_size, and patience must be positive.")
    rates = [learning_rate, weight_decay, min_delta]
    if not np.isfinite(rates).all() or learning_rate <= 0 or min(rates[1:]) < 0:
        raise ValueError("Use a positive learning rate and nonnegative decay/min_delta.")
    if not isinstance(verbose, int) or verbose < 0:
        raise ValueError("verbose must be a nonnegative integer.")
    objective = make_loss(loss)
    classes = class_order(classes)
    X = features(X_train, name="X_train")
    V = features(X_valid, X.shape[1], name="X_valid")
    y = labels(y_train, classes, len(X), name="y_train")
    v = labels(y_valid, classes, len(V), name="y_valid")
    w = None if sample_weight is None else weights(sample_weight, len(X))
    w_valid = (
        None
        if sample_weight_valid is None
        else weights(sample_weight_valid, len(V), name="sample_weight_valid")
    )
    observed = torch.bincount(y, weights=w, minlength=len(classes)) > 0
    if not observed.all():
        missing = [label for rank, label in enumerate(classes) if not observed[rank]]
        raise ValueError(
            "Every declared category (class) needs at least one training observation"
            f"{' with positive weight' if w is not None else ''}; "
            f"missing from y_train: {missing!r}."
        )

    # Localize initialization/shuffle randomness rather than resetting the caller's RNG.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = OrdinalModel(
            X.shape[1],
            len(classes),
            hidden_dims,
            head=head,
            head_options=head_options,
        )
    # standardize=False leaves identity buffers, for callers whose own pipeline
    # already scaled the inputs; scaling twice would otherwise shrink the features.
    if standardize:
        with torch.no_grad():
            model.feature_mean.copy_(X.mean(0))
            scale = X.std(0, unbiased=False)
            model.feature_scale.copy_(torch.where(scale > 0, scale, torch.ones_like(scale)))

    # The shuffle order depends only on the seed and the row count, so weighted and
    # unweighted fits see the same minibatches.
    # Relative weights, normalized once over all training rows in float64.
    tensors = (X, y) if w is None else (X, y, w / w.mean())
    loader = DataLoader(
        TensorDataset(*tensors),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    optim = make_optimizer(
        optimizer, _parameter_groups(model, weight_decay), learning_rate, optimizer_options
    )
    history = []
    best_loss = stop_reference = float("inf")
    stale_epochs = 0
    best_state: dict[str, Any] | None = None
    best_epoch = 0
    stop_reason: StopReason = "max_epochs"

    def mean_scores(inputs, targets, row_weights):
        """Row-weighted NLL, RPS, and training objective over a whole split."""
        totals = {"nll": 0.0, "rps": 0.0, "objective": 0.0}
        with torch.no_grad():
            if row_weights is None:
                for xb, yb in zip(inputs.split(batch_size), targets.split(batch_size), strict=True):
                    log_p = model(xb)
                    totals["nll"] += F.nll_loss(log_p, yb, reduction="sum").item()
                    totals["rps"] += rps_loss(log_p, yb).item() * len(xb)
                    totals["objective"] += objective(log_p, yb).item() * len(xb)
                return {key: value / len(inputs) for key, value in totals.items()}
            batches = zip(
                inputs.split(batch_size),
                targets.split(batch_size),
                row_weights.split(batch_size),
                strict=True,
            )
            for xb, yb, wb in batches:
                batch_weight = wb.sum().item()
                if batch_weight == 0:  # a weighted mean over no weight is undefined
                    continue
                log_p = model(xb)
                totals["nll"] += nll_loss(log_p, yb, wb).item() * batch_weight
                totals["rps"] += rps_loss(log_p, yb, wb).item() * batch_weight
                totals["objective"] += objective(log_p, yb, wb).item() * batch_weight
        total_weight = row_weights.sum().item()
        return {key: value / total_weight for key, value in totals.items()}

    for epoch in range(1, epochs + 1):
        model.train()
        for batch in loader:
            xb, yb = batch[0], batch[1]
            if w is not None and not batch[2].sum() > 0:
                continue  # every row in this minibatch has zero weight
            optim.zero_grad(set_to_none=True)
            batch_loss = _minibatch_objective(
                objective, model(xb), yb, None if w is None else batch[2]
            )
            if not torch.isfinite(batch_loss):
                raise FloatingPointError(
                    "Nonfinite training loss; inspect inputs and learning rate."
                )
            batch_loss.backward()
            optim.step()

        model.eval()
        train, valid = mean_scores(X, y, w), mean_scores(V, v, w_valid)
        train_nll, valid_nll = train["nll"], valid["nll"]
        if not np.isfinite([train_nll, valid_nll, train["objective"]]).all():
            raise FloatingPointError("Nonfinite epoch loss; inspect inputs and learning rate.")
        history.append(
            {
                "epoch": epoch,
                "train_objective": train["objective"],
                "train_nll": train_nll,
                "valid_nll": valid_nll,
                "valid_rps": valid["rps"],
            }
        )
        if verbose and epoch % verbose == 0:
            print(
                f"Epoch {epoch:>4}: train {loss} {train['objective']:.4f}, "
                f"valid NLL {valid_nll:.4f}",
                flush=True,
            )
        if valid_nll < best_loss:
            best_loss, best_epoch = valid_nll, epoch
            best_state = deepcopy(model.state_dict())
        if valid_nll < stop_reference - min_delta:
            stop_reference, stale_epochs = valid_nll, 0
        else:
            stale_epochs += 1
        if stale_epochs >= patience:
            stop_reason = "patience"
            break

    # Epoch 1 always stores a state: epochs >= 1, and a nonfinite loss has raised.
    assert best_state is not None
    if verbose:
        print(
            f"Stopped after {len(history)} epochs ({stop_reason}); "
            f"restored epoch {best_epoch}, valid NLL {best_loss:.4f}.",
            flush=True,
        )
    model.load_state_dict(best_state)
    return FitResult(
        Predictor(model, classes),
        history,
        best_epoch,
        head,
        loss,
        stop_reason,
    )


def _minibatch_objective(
    objective: Loss,
    log_p: torch.Tensor,
    targets: torch.Tensor,
    relative_weights: torch.Tensor | None,
) -> torch.Tensor:
    """Training loss for one minibatch.

    Without weights this is the objective's mean over the batch rows. With
    relative weights ``r_i = w_i / mean(w)``, the mean taken over all training
    rows, it is ``sum(r_i * loss_i) / batch_rows``. Its expectation over a
    uniformly drawn minibatch is the weighted mean loss over all training rows,
    ``sum(w * loss) / sum(w)``. Normalizing within each batch instead, by the
    batch's own total weight, would give every batch equal influence whatever
    its weight, and with one row per batch would cancel the weights entirely.
    """
    if relative_weights is None:
        return objective(log_p, targets)
    # The objective returns sum(r * loss) / sum(r); rescale by sum(r) / batch_rows.
    return objective(log_p, targets, relative_weights) * relative_weights.mean()


def make_optimizer(
    optimizer: str | Callable[..., torch.optim.Optimizer],
    param_groups: list[dict[str, Any]],
    learning_rate: float,
    options: Mapping[str, Any] | None = None,
) -> torch.optim.Optimizer:
    """Build the optimizer `fit` steps with; see `fit` for the arguments.

    Every group in `param_groups` carries its own ``weight_decay``, so `options`
    may not set it, nor ``lr`` or ``params``.
    """
    options = dict(options or {})
    reserved = sorted({"params", "lr", "weight_decay"} & options.keys())
    if reserved:
        raise ValueError(
            f"optimizer_options may not contain {reserved}; set the step size and "
            "weight decay with the learning_rate and weight_decay arguments."
        )
    if isinstance(optimizer, str):
        if optimizer not in OPTIMIZERS:
            raise ValueError(
                f"Unknown optimizer {optimizer!r}; use one of {sorted(OPTIMIZERS)} "
                "or pass a torch.optim.Optimizer class."
            )
        builder: Callable[..., torch.optim.Optimizer] = OPTIMIZERS[optimizer]
    elif callable(optimizer):
        builder = optimizer
    else:
        raise TypeError(
            "optimizer must be a name from OPTIMIZERS, a torch.optim.Optimizer class, "
            f"or a callable that builds one; got {type(optimizer).__name__}."
        )
    name = getattr(builder, "__name__", repr(builder))
    is_lbfgs = isinstance(builder, type) and issubclass(builder, torch.optim.LBFGS)
    if is_lbfgs:  # a separate flag keeps mypy from narrowing builder to type
        raise ValueError(
            "LBFGS is not supported: it needs a loss closure at every step, "
            "which this minibatch training loop does not provide."
        )
    try:
        built = builder(param_groups, lr=learning_rate, **options)
    except TypeError as error:
        raise ValueError(f"Invalid optimizer_options for {name}: {error}") from error
    if not isinstance(built, torch.optim.Optimizer):
        raise TypeError(
            f"optimizer {name} returned {type(built).__name__}, not a torch.optim.Optimizer."
        )
    decayed = any(group.get("weight_decay", 0) for group in param_groups)
    if decayed and "weight_decay" not in built.defaults:
        # Without this check the decay would be stored on the groups and ignored.
        raise ValueError(f"{name} has no weight_decay option; pass weight_decay=0.")
    return built


def _parameter_groups(model: OrdinalModel, weight_decay: float) -> list[dict[str, Any]]:
    """Parameter groups: weight decay on the network, never on a head's global parameters.

    A head's own parameters, as opposed to those of its layers, do not depend on
    the input: the proportional-odds cutpoint gaps, the adjacent-category
    intercepts, and the s-concave shape parameter. Decaying them would shrink
    the fitted distribution toward evenly spaced cutpoints, equal adjacent odds,
    or a particular value of the shape parameter: a prior on the outcome distribution rather than
    a penalty on network complexity. Heads without such parameters contribute
    an empty undecayed group.
    """
    global_params = list(model.head.parameters(recurse=False))
    global_ids = {id(parameter) for parameter in global_params}
    decayed = [parameter for parameter in model.parameters() if id(parameter) not in global_ids]
    return [
        {"params": decayed, "weight_decay": weight_decay},
        {"params": global_params, "weight_decay": 0.0},
    ]
