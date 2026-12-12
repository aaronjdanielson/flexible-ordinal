"""One CPU training loop, shared by every head and objective.

The training objective is selectable; checkpoint selection stays on validation
NLL so that heads and losses remain comparable on the same probability score.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
from numpy.typing import ArrayLike
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from .data import Label, class_order, features, labels
from .losses import make_loss
from .losses import rps as rps_loss
from .model import OrdinalModel
from .predict import Predictor

StopReason = Literal["patience", "max_epochs"]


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
    patience: int = 20,
    min_delta: float = 1e-4,
    seed: int = 0,
    standardize: bool = True,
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
        Adam step size.
    weight_decay : float, default 1e-4
        Adam weight decay on the network weights, excluding input-independent
        head parameters (proportional-odds cutpoint gaps, adjacent-category
        intercepts, the s-concave shape).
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
    objective = make_loss(loss)
    classes = class_order(classes)
    X = features(X_train, name="X_train")
    V = features(X_valid, X.shape[1], name="X_valid")
    y = labels(y_train, classes, len(X), name="y_train")
    v = labels(y_valid, classes, len(V), name="y_valid")
    if len(y.unique()) != len(classes):
        missing = [label for rank, label in enumerate(classes) if not (y == rank).any()]
        raise ValueError(
            "Every declared category needs at least one training observation; "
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

    loader = DataLoader(
        TensorDataset(X, y),
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    optimizer = torch.optim.Adam(_parameter_groups(model, weight_decay), lr=learning_rate)
    history = []
    best_loss = stop_reference = float("inf")
    stale_epochs = 0
    best_state = None
    best_epoch = 0
    stop_reason: StopReason = "max_epochs"

    def mean_scores(inputs, targets):
        """Row-weighted NLL, RPS, and training objective over a whole split."""
        totals = {"nll": 0.0, "rps": 0.0, "objective": 0.0}
        with torch.no_grad():
            for xb, yb in zip(inputs.split(batch_size), targets.split(batch_size), strict=True):
                log_p = model(xb)
                totals["nll"] += F.nll_loss(log_p, yb, reduction="sum").item()
                totals["rps"] += rps_loss(log_p, yb).item() * len(xb)
                totals["objective"] += objective(log_p, yb).item() * len(xb)
        return {key: value / len(inputs) for key, value in totals.items()}

    for epoch in range(1, epochs + 1):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            batch_loss = objective(model(xb), yb)
            if not torch.isfinite(batch_loss):
                raise FloatingPointError(
                    "Nonfinite training loss; inspect inputs and learning rate."
                )
            batch_loss.backward()
            optimizer.step()

        model.eval()
        train, valid = mean_scores(X, y), mean_scores(V, v)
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

    model.load_state_dict(best_state)
    return FitResult(
        Predictor(model, classes),
        history,
        best_epoch,
        head,
        loss,
        stop_reason,
    )


def _parameter_groups(model: OrdinalModel, weight_decay: float) -> list[dict]:
    """Adam groups: weight decay on the network, never on a head's global parameters.

    A head's own parameters, as opposed to those of its layers, do not depend on
    the input: the proportional-odds cutpoint gaps, the adjacent-category
    intercepts, and the s-concave shape parameter. Decaying them would shrink
    the fitted distribution toward evenly spaced cutpoints, equal adjacent odds,
    or a particular tail index: a prior on the outcome distribution rather than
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
