"""Training objectives as pure functions of normalized category log probabilities.

Each returns a mean over observations. The two cumulative objectives average
over the K-1 boundaries before averaging over rows, so they are not scaled by
K relative to the categorical NLL. Record that convention: it interacts with
the strength of weight decay.

Cumulative quantities come from `logcumsumexp` in both directions rather than
`log(1 - cdf)`, so tail boundaries keep finite values and gradients without
probability clipping.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from types import MappingProxyType

import torch
from torch.nn import functional as F

Loss = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]


def log_cdf_and_survival(log_p):
    """Return (log P(Y <= k), log P(Y > k)) for k = 0,...,K-2, in log space."""
    log_cdf = torch.logcumsumexp(log_p, dim=1)[:, :-1]
    reversed_log_p = log_p.flip(1)
    log_survival = torch.logcumsumexp(reversed_log_p, dim=1).flip(1)[:, 1:]
    return log_cdf, log_survival


def _boundary_targets(y_ranks, n_classes):
    """1{Y_i <= k} for k = 0,...,K-2, with y_ranks zero-based."""
    boundaries = torch.arange(n_classes - 1, device=y_ranks.device)
    return (y_ranks[:, None] <= boundaries[None, :]).to(torch.get_default_dtype())


def nll(log_p, y_ranks):
    """Negative log probability of the observed category."""
    return F.nll_loss(log_p, y_ranks)


def cumulative_bce(log_p, y_ranks):
    """Binary cross-entropy over the K-1 cumulative events, averaged over boundaries.

    With the proportional-odds head this is the CORAL objective under the
    identification b_k = -alpha_k, differing from the original only in that the
    cutpoint order is enforced by construction rather than obtained at an optimum.
    """
    log_cdf, log_survival = log_cdf_and_survival(log_p)
    targets = _boundary_targets(y_ranks, log_p.shape[1]).to(log_cdf.dtype)
    per_boundary = -(targets * log_cdf + (1.0 - targets) * log_survival)
    return per_boundary.mean()


def rps(log_p, y_ranks):
    """Ranked probability score: squared CDF error, averaged over boundaries then rows."""
    log_cdf, _ = log_cdf_and_survival(log_p)
    targets = _boundary_targets(y_ranks, log_p.shape[1]).to(log_cdf.dtype)
    return (log_cdf.exp() - targets).square().mean()


LOSSES: Mapping[str, Loss] = MappingProxyType(
    {"nll": nll, "cumulative_bce": cumulative_bce, "rps": rps}
)
"""Training objectives by name. Read-only."""


def make_loss(name: str) -> Loss:
    """Look up a training objective by name."""
    if name not in LOSSES:
        raise ValueError(f"Unknown loss {name!r}; choose from {sorted(LOSSES)}.")
    return LOSSES[name]
