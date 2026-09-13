"""One CPU training loop, shared by every head and objective.

The training objective is selectable; checkpoint selection stays on validation
NLL so that heads and losses remain comparable on the same probability score.
"""

from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

from .data import class_order, features, labels
from .losses import make_loss
from .losses import rps as rps_loss
from .model import OrdinalModel
from .predict import Predictor


@dataclass
class FitResult:
    predictor: Predictor
    history: list[dict]
    best_epoch: int
    head: str = "proportional_odds"
    loss: str = "nll"


def fit(
    X_train, y_train, X_valid, y_valid, *, classes,
    head="proportional_odds", loss="nll", head_options=None,
    hidden_dims=(32, 32), epochs=200, batch_size=128,
    learning_rate=1e-3, weight_decay=1e-4, patience=20,
    min_delta=1e-4, seed=0, standardize=True,
):
    """Fit a fresh model and restore the lowest-validation-NLL checkpoint.

    head selects the probability parameterization and loss the training objective;
    the defaults are the proportional-odds model trained with categorical NLL.
    Checkpoint selection always uses validation NLL, including when training
    optimizes cumulative_bce or rps, so that fits stay comparable.

    classes explicitly lists the labels from lowest to highest. Numeric features
    must be finite and in the same column order in every split. Validation rows
    select the epoch only; test rows must be kept outside this call. weight_decay
    regularizes the score network, not the cutpoint gaps. This is point estimation.
    """
    if min(epochs, batch_size, patience) < 1:
        raise ValueError("epochs, batch_size, and patience must be positive.")
    rates = [learning_rate, weight_decay, min_delta]
    if not np.isfinite(rates).all() or learning_rate <= 0 or min(rates[1:]) < 0:
        raise ValueError("Use a positive learning rate and nonnegative decay/min_delta.")
    objective = make_loss(loss)
    classes = class_order(classes)
    X = features(X_train)
    V = features(X_valid, X.shape[1])
    y = labels(y_train, classes, len(X))
    v = labels(y_valid, classes, len(V))
    if len(y.unique()) != len(classes):
        raise ValueError("Every declared category needs at least one training observation.")

    # Localize initialization/shuffle randomness rather than resetting the caller's RNG.
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = OrdinalModel(
            X.shape[1], len(classes), hidden_dims, head=head, head_options=head_options,
        )
    # standardize=False leaves identity buffers, for callers whose own pipeline
    # already scaled the inputs; scaling twice would otherwise shrink the features.
    if standardize:
        with torch.no_grad():
            model.feature_mean.copy_(X.mean(0))
            scale = X.std(0, unbiased=False)
            model.feature_scale.copy_(torch.where(scale > 0, scale, torch.ones_like(scale)))

    loader = DataLoader(
        TensorDataset(X, y), batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    # weight_decay regularizes the score network, never the cutpoint gaps; heads
    # without gaps simply contribute an empty undecayed group.
    gap_params = [
        parameter for name, parameter in model.named_parameters()
        if name.endswith("raw_gaps")
    ]
    gap_ids = {id(parameter) for parameter in gap_params}
    decayed = [
        parameter for parameter in model.parameters() if id(parameter) not in gap_ids
    ]
    optimizer = torch.optim.Adam([
        {"params": decayed, "weight_decay": weight_decay},
        {"params": gap_params, "weight_decay": 0.0},
    ], lr=learning_rate)
    history = []
    best_loss = stop_reference = float("inf")
    stale_epochs = 0
    best_state = None
    best_epoch = 0

    def mean_scores(inputs, targets):
        """Row-weighted NLL, RPS, and training objective over a whole split."""
        totals = {"nll": 0.0, "rps": 0.0, "objective": 0.0}
        with torch.no_grad():
            for xb, yb in zip(inputs.split(batch_size), targets.split(batch_size)):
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
                raise FloatingPointError("Nonfinite training loss; inspect inputs and learning rate.")
            batch_loss.backward()
            optimizer.step()

        model.eval()
        train, valid = mean_scores(X, y), mean_scores(V, v)
        train_nll, valid_nll = train["nll"], valid["nll"]
        if not np.isfinite([train_nll, valid_nll, train["objective"]]).all():
            raise FloatingPointError("Nonfinite epoch loss; inspect inputs and learning rate.")
        history.append({
            "epoch": epoch,
            "train_objective": train["objective"],
            "train_nll": train_nll,
            "valid_nll": valid_nll,
            "valid_rps": valid["rps"],
        })
        if valid_nll < best_loss:
            best_loss, best_epoch = valid_nll, epoch
            best_state = deepcopy(model.state_dict())
        if valid_nll < stop_reference - min_delta:
            stop_reference, stale_epochs = valid_nll, 0
        else:
            stale_epochs += 1
        if stale_epochs >= patience:
            break

    model.load_state_dict(best_state)
    return FitResult(Predictor(model, classes), history, best_epoch, head, loss)
