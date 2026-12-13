"""Training objectives as pure functions of normalized category log probabilities.

Each returns a mean over observations, or the weighted mean
``sum(w * loss) / sum(w)`` when row weights are given. The two cumulative
objectives average over the K-1 boundaries before averaging over rows, so they
are not scaled by K relative to the categorical NLL. Record that convention: it
interacts with the strength of weight decay.

Cumulative quantities come from `logcumsumexp` in both directions rather than
`log(1 - cdf)`, so tail boundaries keep finite values and gradients without
probability clipping.
"""

from __future__ import annotations

from collections.abc import Mapping
from types import MappingProxyType
from typing import Protocol

import torch
from torch.nn import functional as F


class Loss(Protocol):
    """A training objective: ``(log_p, y_ranks, sample_weight=None) -> scalar``."""

    def __call__(
        self,
        log_p: torch.Tensor,
        y_ranks: torch.Tensor,
        sample_weight: torch.Tensor | None = None,
    ) -> torch.Tensor: ...


def log_cdf_and_survival(log_p: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (log P(Y <= k), log P(Y > k)) for k = 0,...,K-2, in log space."""
    log_cdf = torch.logcumsumexp(log_p, dim=1)[:, :-1]
    reversed_log_p = log_p.flip(1)
    log_survival = torch.logcumsumexp(reversed_log_p, dim=1).flip(1)[:, 1:]
    return log_cdf, log_survival


def _boundary_targets(y_ranks: torch.Tensor, n_classes: int) -> torch.Tensor:
    """1{Y_i <= k} for k = 0,...,K-2, with y_ranks zero-based."""
    boundaries = torch.arange(n_classes - 1, device=y_ranks.device)
    return (y_ranks[:, None] <= boundaries[None, :]).to(torch.get_default_dtype())


def _weighted_mean(per_row: torch.Tensor, sample_weight: torch.Tensor) -> torch.Tensor:
    """sum(w * loss) / sum(w), in the dtype of the per-row losses."""
    weights = sample_weight.to(per_row.dtype)
    return (weights * per_row).sum() / weights.sum()


def nll(
    log_p: torch.Tensor, y_ranks: torch.Tensor, sample_weight: torch.Tensor | None = None
) -> torch.Tensor:
    """Negative log probability of the observed category."""
    if sample_weight is None:
        return F.nll_loss(log_p, y_ranks)
    return _weighted_mean(F.nll_loss(log_p, y_ranks, reduction="none"), sample_weight)


def cumulative_bce(
    log_p: torch.Tensor, y_ranks: torch.Tensor, sample_weight: torch.Tensor | None = None
) -> torch.Tensor:
    """Binary cross-entropy over the K-1 cumulative events, averaged over boundaries.

    With the proportional-odds head this is the CORAL objective under the
    identification b_k = -alpha_k, differing from the original only in that the
    cutpoint order is enforced by construction rather than obtained at an optimum.
    """
    log_cdf, log_survival = log_cdf_and_survival(log_p)
    below = _boundary_targets(y_ranks, log_p.shape[1]).bool()
    # Select the observed side rather than multiplying by the 0/1 targets, so an
    # exact zero mass on the other side (log 0 = -inf) cannot produce 0 * -inf.
    per_boundary = -torch.where(below, log_cdf, log_survival)
    if sample_weight is None:
        return per_boundary.mean()
    return _weighted_mean(per_boundary.mean(dim=1), sample_weight)


def rps(
    log_p: torch.Tensor, y_ranks: torch.Tensor, sample_weight: torch.Tensor | None = None
) -> torch.Tensor:
    """Ranked probability score: squared CDF error, averaged over boundaries then rows."""
    log_cdf, log_survival = log_cdf_and_survival(log_p)
    below = _boundary_targets(y_ranks, log_p.shape[1]).bool()
    # (C - 1)^2 is S^2 for the survival probability S = 1 - C. Using S directly
    # keeps its precision when C rounds to one, rather than subtracting from it.
    squared = torch.where(below, log_survival.exp(), log_cdf.exp()).square()
    if sample_weight is None:
        return squared.mean()
    return _weighted_mean(squared.mean(dim=1), sample_weight)


LOSSES: Mapping[str, Loss] = MappingProxyType(
    {"nll": nll, "cumulative_bce": cumulative_bce, "rps": rps}
)
"""Training objectives by name. Read-only."""


def make_loss(name: str) -> Loss:
    """Look up a training objective by name."""
    if name not in LOSSES:
        raise ValueError(f"Unknown loss {name!r}; choose from {sorted(LOSSES)}.")
    return LOSSES[name]
