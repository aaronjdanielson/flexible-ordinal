"""One CPU training loop, shared by every head and objective.

The training objective is selectable; checkpoint selection stays on validation
NLL so that heads and losses remain comparable on the same probability score.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Literal

import numpy as np
import torch
from numpy.typing import ArrayLike
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from ._encoder import Encoder
from .categorical import prepare_inputs
from .data import Label, class_order, labels, weights
from .heads import AdjacentCategoryHead, ProportionalOddsHead
from .laplace import LaplaceConfig, resolve_laplace
from .losses import Loss, make_loss
from .losses import nll as nll_loss
from .losses import rps as rps_loss
from .model import OrdinalModel
from .predict import Predictor

StopReason = Literal["patience", "max_epochs"]
DEFAULT_BATCH_SIZE = 128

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


def _training_batches(
    loader: DataLoader, merge_singleton: bool
) -> Iterator[Sequence[torch.Tensor]]:
    """Keep every shuffled row when BatchNorm would see a final batch of one."""
    if not merge_singleton:
        yield from loader
        return

    batches = iter(loader)
    for _ in range(len(loader) - 2):
        yield next(batches)
    previous, last = next(batches), next(batches)
    yield tuple(torch.cat(pair) for pair in zip(previous, last, strict=True))


# Dropout consumes the CPU generator throughout training, including on failed fits.
@torch.random.fork_rng(devices=[])
def fit(
    X_train: ArrayLike,
    y_train: ArrayLike,
    X_valid: ArrayLike,
    y_valid: ArrayLike,
    *,
    classes: Sequence[Label],
    head: str = "proportional_odds",
    loss: str = "nll",
    laplace: bool | LaplaceConfig = False,
    head_options: Mapping[str, Any] | None = None,
    frequency_init: bool = True,
    encoder: Encoder | None = None,
    hidden_dims: Sequence[int] | int = (32, 32),
    n_layers: int | None = None,
    normalization: str | None = None,
    activation: str = "silu",
    dropout: float = 0.0,
    residual: bool = False,
    feature_gates: bool | Sequence[int | str] = False,
    categorical_features: Mapping[int | str, int] | None = None,
    epochs: int = 200,
    batch_size: int = DEFAULT_BATCH_SIZE,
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
    With ``laplace=True``, the encoder from the selected epoch stays fixed while
    the training rows determine a Gaussian approximation to the head posterior.

    Parameters
    ----------
    X_train, X_valid : array-like of shape (n_rows, n_features)
        Features in the same column order. Declare categorical columns with
        ``categorical_features``. Other columns must contain finite numbers.
    y_train, y_valid : array-like of shape (n_rows,)
        Category labels drawn from `classes`. Every category must occur in
        ``y_train``; ``y_valid`` may cover a subset.
    classes : sequence of str or int
        All categories, listed from lowest to highest. Only their order is used,
        never their numeric spacing.
    head : str, default "proportional_odds"
        Probability model: "proportional_odds", "cumulative", "continuation",
        "adjacent", "log_concave", "s_concave", "interlacing", or "softmax";
        see `HEADS`.
    loss : {"nll", "cumulative_bce", "rps"}
        Training objective; see `LOSSES`.
    laplace : bool or LaplaceConfig, default False
        Fit a Laplace approximation to the head posterior after checkpoint
        selection. It uses the categorical likelihood for every training loss.
        The point predictions and training history stay unchanged. Access the
        approximation through ``result.predictor.posterior``.
    head_options : mapping, optional
        Keyword arguments for the head's constructor. No current head takes any.
    frequency_init : bool, default True
        Start the proportional-odds and adjacent-category heads at the training
        category frequencies (weighted when `sample_weight` is given): zero score
        weights, and cutpoints or intercepts set from the empirical category
        shares, so the initial model predicts the marginal distribution for
        every row. False keeps PyTorch's random score layer, with evenly spaced
        cutpoints or zero intercepts. Other heads ignore it.
    encoder : torch.nn.Module or callable, optional
        Replace the MLP with a copy of this module or a fresh module built by
        calling encoder(input_width) after the optional embeddings and gates.
        It must return a floating matrix with one fixed-width vector per row.
    hidden_dims : sequence of int or int, default (32, 32)
        Widths of the hidden layers. An integer specifies a common width.
        Use ``()`` to apply the head directly to the encoded features.
    n_layers : int, optional
        Number of layers when repeating a single width (default width 32).
    normalization : {"layernorm", "batchnorm", None}, default None
        Optional normalization after each hidden linear layer, before activation.
    activation : str, default "silu"
        Hidden activation, for example "relu", "gelu" or "tanh".
    dropout : float, default 0
        Fraction of activated hidden units dropped during training.
    residual : bool, default False
        Add each hidden layer's input after dropout. A learned bias-free
        projection matches widths when they differ.
    feature_gates : bool or sequence of column indices or names, default False
        Learn a sigmoid gate per selected input column, including all embedding
        coordinates together for a categorical feature. True selects all columns.
    categorical_features : mapping, optional
        Map column indices or DataFrame names to embedding widths. Only training
        rows define the vocabulary. Unseen values receive a zero vector.
    epochs : int, default 200
        Maximum number of passes over the training rows.
    batch_size : int, default 128
        Minibatch size for optimization and for scoring whole splits. BatchNorm
        needs at least two rows per training batch. A final singleton joins the
        preceding batch.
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
        Seeds initialization, dropout and minibatch order. The caller's CPU RNG
        state is restored on return.
    standardize : bool, default True
        Center and scale numeric features with training-row means and population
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
    if not isinstance(frequency_init, bool):
        raise ValueError("frequency_init must be True or False.")
    config = resolve_laplace(laplace)
    objective = make_loss(loss)
    classes = class_order(classes)
    X, V, categories, gates = prepare_inputs(X_train, X_valid, categorical_features, feature_gates)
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

    torch.default_generator.manual_seed(seed)
    model = OrdinalModel(
        X.shape[1],
        len(classes),
        hidden_dims,
        head=head,
        head_options=head_options,
        n_layers=n_layers,
        normalization=normalization,
        activation=activation,
        dropout=dropout,
        residual=residual,
        feature_gates=gates,
        encoder=encoder,
        embeddings=categories.embeddings if categories is not None else None,
    )
    batch_norm = any(
        isinstance(layer, torch.nn.modules.batchnorm._BatchNorm)
        for layer in model.feature_net.modules()
    )
    if batch_norm and batch_size == 1:
        raise ValueError("batchnorm requires batch_size >= 2 during training.")
    merge_singleton = batch_norm and len(X) % batch_size == 1

    # Embedding indices always retain their original integer codes.
    if standardize and len(model.embeddings) < X.shape[1]:
        numeric = (
            [i for i in range(X.shape[1]) if i not in model.embeddings]
            if model.embeddings
            else slice(None)
        )
        values = X[:, numeric]
        with torch.no_grad():
            model.feature_mean[numeric] = values.mean(0)
            scale = values.std(0, unbiased=False)
            model.feature_scale[numeric] = torch.where(scale > 0, scale, torch.ones_like(scale))
    # After the model is built, so the rest of the network's random initialization
    # is the same with or without it.
    if frequency_init and isinstance(model.head, (ProportionalOddsHead, AdjacentCategoryHead)):
        _start_at_frequencies(model.head, y, w, len(classes))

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
        for batch in _training_batches(loader, merge_singleton):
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
    predictor = Predictor(model, classes, categories)
    if config is not None:
        predictor.fit_laplace(
            X_train, y_train, sample_weight=sample_weight, config=config, batch_size=batch_size
        )
    return FitResult(
        predictor,
        history,
        best_epoch,
        head,
        loss,
        stop_reason,
    )


def _start_at_frequencies(
    head: ProportionalOddsHead | AdjacentCategoryHead,
    ranks: torch.Tensor,
    row_weights: torch.Tensor | None,
    n_classes: int,
) -> None:
    """Make a proportional-odds or adjacent-category head predict the training
    category frequencies for every row.

    Both heads start with zero score weights, so every row has the score set by
    the bias. Every category has positive training weight, so every log below
    is finite.

    Proportional odds: with ``b_k`` the empirical logit of P(Y <= k), the score
    ``-b_1`` and cutpoints ``alpha_k = b_k - b_1`` (the first is anchored at
    zero) give P(Y <= k | x) = sigmoid(b_k), and each gap is positive.

    Adjacent category: with ``r_k = log(n_{k+1} / n_k)`` the empirical log ratio
    of adjacent category counts, the score ``r_1`` and intercepts
    ``beta_k = r_k - r_1`` (``beta_1`` is anchored at zero) give
    log[P(Y = k+1 | x) / P(Y = k | x)] = r_k.
    """
    counts = torch.bincount(ranks, weights=row_weights, minlength=n_classes).double()
    with torch.no_grad():
        head.score.weight.zero_()
        if isinstance(head, AdjacentCategoryHead):
            log_ratios = counts[1:].log() - counts[:-1].log()
            head.score.bias.fill_(log_ratios[0].item())
            head.intercepts.copy_(log_ratios[1:] - log_ratios[0])
            return
        below = counts.cumsum(0)[:-1]  # mass at or below each boundary
        above = counts.flip(0).cumsum(0).flip(0)[1:]  # mass above it
        # b_{k+1} - b_k, written so it stays positive however small a category's share.
        gaps = torch.log1p(counts[1:-1] / below[:-1]) + torch.log1p(counts[1:-1] / above[1:])
        head.score.bias.fill_(-(below[0].log() - above[0].log()).item())
        head.raw_gaps.copy_(gaps + torch.log(-torch.expm1(-gaps)))  # softplus inverse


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
