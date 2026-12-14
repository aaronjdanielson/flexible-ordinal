"""Probability heads: shared features to normalized category log probabilities.

Every head maps Tensor[rows, features] to Tensor[rows, K] log probabilities.
Heads differ in the structure they impose; they do not differ in that contract.
Properties such as `latent_score` and `cutpoints` belong to the heads that
define them, so generic training and prediction must not assume they exist.
"""

from __future__ import annotations

import inspect
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F


def cutpoints(raw_gaps):
    """K-1 finite cutpoints: the first is zero, the remaining gaps are positive."""
    return torch.cat([raw_gaps.new_zeros(1), F.softplus(raw_gaps).cumsum(0)])


def assert_normalized(log_p, tolerance=1e-5):
    """Raise if category log probabilities do not sum to one.

    Probabilities are never clipped or renormalized in place: a violation means
    the parameters left the range the likelihood identity can represent, and
    silently rescaling would hide that.
    """
    total = log_p.logsumexp(dim=1)
    worst = float(total.abs().max().detach())
    if not (worst < tolerance):
        raise FloatingPointError(
            f"Category probabilities sum to exp({worst:.3g}) != 1. Cutpoints are "
            "probably too far apart to be represented; rescale the features or "
            "reduce the cutpoint magnitudes."
        )


def ordered_log_probs(score, raw_gaps, validate=True):
    """Return (rows, K) log probabilities under standard logistic latent noise.

    For neighboring logits a < b with gap d = softplus(rho),
    log(sigmoid(b) - sigmoid(a))
      = logsigmoid(b) + logsigmoid(-a) + logsigmoid(rho).
    The last equality uses 1 - exp(-softplus(rho)) = sigmoid(rho).
    It avoids cancellation and remains usable for tiny gaps and extreme scores.

    The identity assumes the represented gap b - a equals softplus(rho) exactly.
    Very large cutpoints break that: adjacent cutpoints round to the same float
    while logsigmoid(rho) still contributes the intended positive gap, so the
    probabilities stop summing to one. Computing in float64 pushes that boundary
    far out; `assert_normalized` catches whatever remains beyond it.
    """
    dtype = torch.promote_types(score.dtype, raw_gaps.dtype)
    score = score.to(torch.float64)
    raw_gaps = raw_gaps.to(torch.float64)
    z = cutpoints(raw_gaps)[None, :] - score[:, None]
    first = F.logsigmoid(z[:, :1])
    middle = F.logsigmoid(z[:, 1:]) + F.logsigmoid(-z[:, :-1])
    middle = middle + F.logsigmoid(raw_gaps)[None, :]
    last = F.logsigmoid(-z[:, -1:])
    log_p = torch.cat([first, middle, last], dim=1)
    if validate:
        assert_normalized(log_p)
    return log_p.to(dtype)


class ProportionalOddsHead(nn.Module):
    """Shared scalar score and global ordered cutpoints; constant logit-CDF gaps.

    h(k, x) = alpha_k - f(x). The first finite cutpoint is anchored at zero and
    subsequent gaps are softplus of free parameters, so the ordering holds
    throughout training rather than only at an optimum.
    """

    name = "proportional_odds"

    def __init__(self, in_features, n_classes):
        super().__init__()
        self.n_classes = n_classes
        self.score = nn.Linear(in_features, 1)
        self.raw_gaps = nn.Parameter(torch.zeros(n_classes - 2))

    @property
    def cutpoints(self):
        """Reported in float64.

        In float32, softplus underflows to exactly zero below about -104, so
        adjacent cutpoints would be displayed as tied even though the likelihood
        still separates them: `ordered_log_probs` takes its gap from
        logsigmoid(raw_gaps), independently of the collapsed cutpoint values.
        """
        return cutpoints(self.raw_gaps.double())

    def latent_score(self, features):
        return self.score(features).squeeze(-1)

    def forward(self, features, *, validate=True):
        return ordered_log_probs(self.latent_score(features), self.raw_gaps, validate=validate)


class SoftmaxHead(nn.Module):
    """Unrestricted category logits; the multiclass control with no ordinal structure."""

    name = "softmax"

    def __init__(self, in_features, n_classes):
        super().__init__()
        self.n_classes = n_classes
        self.logits = nn.Linear(in_features, n_classes)

    def forward(self, features, *, validate=True):
        return F.log_softmax(self.logits(features), dim=1)


def continuation_log_probs(z, validate=True):
    """Return (rows, K) log probabilities from K-1 conditional continuation logits.

    Mathematical boundaries k=1,...,K-1 occupy columns k-1. Each logit
    parameterizes r_k = P(Y > k | Y >= k), so by the chain rule

        P(Y = k) = (1 - r_k) * prod_{j<k} r_j,     P(Y = K) = prod_j r_j.

    Everything is accumulated in log space as sums of logsigmoid terms, so the
    result is normalized for *arbitrary* logits and needs no ordering constraint:
    the products telescope exactly. This is the structural difference from
    differencing independent cumulative classifiers, where nothing prevents the
    survival curve from rising and the differences from going negative.
    Accumulation and returned log probabilities use float64: several finite
    float32 log probabilities can otherwise overflow when added along a path.
    """
    z = z.to(torch.float64)
    log_continue = F.logsigmoid(z)  # log r_k
    log_stop = F.logsigmoid(-z)  # log (1 - r_k)
    prefix = log_continue.cumsum(dim=1)  # sum_{j<=k} log r_j
    carried = torch.cat([prefix.new_zeros(len(prefix), 1), prefix[:, :-1]], dim=1)
    log_p = torch.cat([log_stop + carried, prefix[:, -1:]], dim=1)
    if validate:
        if not torch.isfinite(log_p).all():
            raise FloatingPointError("Continuation head produced nonfinite log probabilities.")
        assert_normalized(log_p)
    return log_p


class ContinuationHead(nn.Module):
    """CORN-style sequential conditional factorization.

    K-1 continuation logits share the feature network but have separate final
    weights, so this drops the shared-score restriction: a feature may act
    differently at every boundary. Trained with the ordinary categorical NLL it
    has the CORN conditional-subset likelihood numerator: the indicator
    1{Y >= k} selects precisely the terms on the observed category's path.
    Our common NLL divides by rows; the original CORN loss divides by the
    number of eligible binary tasks. Other common losses remain available,
    but those head/loss combinations are not the original CORN objective.

    Unlike a cumulative head there are no cutpoints and no shared latent
    location. The derived survival probabilities cannot cross, although the
    continuation probabilities themselves need not be ordered. Every finite
    logit vector defines a valid distribution in exact arithmetic.
    """

    name = "continuation"

    def __init__(self, in_features, n_classes):
        super().__init__()
        self.n_classes = n_classes
        self.logits = nn.Linear(in_features, n_classes - 1)

    def forward(self, features, *, validate=True):
        return continuation_log_probs(self.logits(features), validate=validate)


def interlacing_log_probs(logits, validate=True):
    """Return (rows, K) log probabilities from K-1 boundary gate logits.

    Column j-1 holds the logit of the gate q_j for boundary j, between categories
    j and j+1. Each category collects one factor per boundary,

        p_k = prod_{j<k} (1 - (1 - q_j) / (k - j)) * prod_{j>=k} (1 - q_j / (j - k + 1))
            = prod_j |k - j - 1 + q_j| / ((k - 1)! (K - k)!),

    the residue at k of prod_j (t - z_j) / prod_i (t - i), where z_j = j + 1 - q_j
    interlaces the ranks 1 < z_1 < 2 < ... < z_{K-1} < K. Kerov showed that these
    weights are positive and sum to one for every interlacing sequence, so every
    finite logit vector gives a valid distribution. Each factor involves a single
    gate, so the log likelihood is a sum of one term per boundary.

    The boundaries adjacent to category k contribute log q_{k-1} and log(1 - q_k),
    computed as log-sigmoids. Every other factor is d + q_j or d + 1 - q_j with an
    integer d >= 1, so no term underflows or cancels. Accumulation and returned
    log probabilities use float64.
    """
    z = logits.to(torch.float64)
    n_classes = z.shape[1] + 1
    rank = torch.arange(n_classes, device=z.device)  # k - 1
    offset = rank[:, None] - torch.arange(n_classes - 1, device=z.device)[None, :] - 1
    above = offset >= 0  # category k lies above boundary j
    # The gate toward category k: q_j above the boundary, 1 - q_j below it.
    toward = torch.where(above, z[:, None, :], -z[:, None, :])
    # Distance beyond the adjacent category; clamped where the near branch applies,
    # so that the branch torch.where discards stays finite and so do its gradients.
    beyond = torch.where(above, offset, -offset - 1).clamp(min=1).to(z.dtype)
    near = (offset == 0) | (offset == -1)
    terms = torch.where(near, F.logsigmoid(toward), torch.log(beyond + torch.sigmoid(toward)))
    rank = rank.to(z.dtype)
    log_norm = torch.lgamma(rank + 1) + torch.lgamma(n_classes - rank)  # (k-1)! (K-k)!
    log_p = terms.sum(dim=2) - log_norm
    if validate:
        if not torch.isfinite(log_p).all():
            raise FloatingPointError("Interlacing head produced nonfinite log probabilities.")
        assert_normalized(log_p)
    return log_p


class InterlacingHead(nn.Module):
    """A sequential head that does not depend on which end of the scale it starts from.

    Each boundary j, between categories j and j+1, has a gate q_j(x), one of the
    K-1 outputs. As a generative process: start with all categories, pick one of
    the remaining boundaries uniformly at random, keep the categories above it
    with probability q_j and those below it otherwise, and repeat until one
    category is left. A boundary uses the same gate whenever it is picked.
    Averaging over the random order gives `interlacing_log_probs` exactly. The
    distribution is Kerov's transition measure of an interlacing sequence, and
    the process is his interval shrinkage process (Kerov 2003, Asymptotic
    Representation Theory of the Symmetric Group; product form in Romik 2004).

    A continuation head starts at one end, so its forward and reverse versions
    are different models. Here, reversing the category order and replacing q_j
    by 1 - q_{K-j} reverses the distribution, and a final linear layer can make
    that substitution, so either label order gives the same family of models.
    Every strictly positive distribution has exactly one gate vector. For ranks
    1, ..., K the mean is E[Y | x] = 1 + sum_j q_j(x), and raising any gate
    makes Y stochastically larger. A gate is not the probability of an
    observable event: for K = 3, P(Y > 1) = q_1 + q_2 (1 - q_1) / 2, and the
    head is an equal mixture of forward and reverse continuation models that
    share their gates. Zero logits give a U-shaped distribution,
    (35, 20, 18, 20, 35) / 128 for K = 5.
    """

    name = "interlacing"

    def __init__(self, in_features, n_classes):
        super().__init__()
        self.n_classes = n_classes
        self.logits = nn.Linear(in_features, n_classes - 1)

    def forward(self, features, *, validate=True):
        return interlacing_log_probs(self.logits(features), validate=validate)


def transformation_log_probs(first, raw_gaps, validate=True):
    """Return (rows, K) log probabilities from an ordered transformation h(k, x).

    The conditional CDF is C_k = sigmoid(h(k, x)) with

        h(1, x) = a(x),   h(k, x) = h(k-1, x) + softplus(g_k(x)).

    The gaps vary with x, which relaxes proportional odds while keeping the
    thresholds ordered for every row and every parameter value. Because an
    adjacent gap is still exactly softplus of something, the same cancellation-free
    identity used for constant cutpoints applies unchanged:

        log[sigmoid(b) - sigmoid(a)] = logsigmoid(b) + logsigmoid(-a) + logsigmoid(rho).

    `first` is deliberately unconstrained. Anchoring it at zero would force
    C_1 = 1/2 for every row, and adding a separate feature-dependent shift on top
    of feature-dependent thresholds would make the decomposition unidentified:
    only their difference is estimable, so the transformation is predicted directly.
    """
    first = first.to(torch.float64)
    raw_gaps = raw_gaps.to(torch.float64)
    # Apply the defining recurrence directly. Computing first + cumsum(gaps)
    # first loses small later gaps when a large negative first threshold cancels
    # a large positive gap (e.g. first=-1e20, raw_gaps=[1e20, 0]).
    thresholds = [first]
    for gap in F.softplus(raw_gaps).unbind(dim=1):
        thresholds.append(thresholds[-1] + gap)
    h = torch.stack(thresholds, dim=1)
    head_col = F.logsigmoid(h[:, :1])
    middle = F.logsigmoid(h[:, 1:]) + F.logsigmoid(-h[:, :-1]) + F.logsigmoid(raw_gaps)
    tail = F.logsigmoid(-h[:, -1:])
    log_p = torch.cat([head_col, middle, tail], dim=1)
    if validate:
        if not torch.isfinite(log_p).all():
            raise FloatingPointError("Cumulative head produced nonfinite log probabilities.")
        assert_normalized(log_p)
    return log_p


class FlexibleCumulativeHead(nn.Module):
    """ONTRAM-style complex-intercept head with input-dependent softplus gaps.

    One free first threshold logit and K-2 positive gaps, all functions of the
    shared features. The proportional-odds head is the special case in which the
    gaps do not depend on x, so this nests it: constant gaps and a first value of
    -f(x) reproduce its distribution. This is mathematical nesting, not a promise
    of bitwise equality between different floating-point accumulation orders.
    ONTRAM's published exponential gaps are replaced by softplus here; this is
    a related parameterization, not a reproduction of its complete architecture.

    Thresholds stay ordered for arbitrary parameters, so the distribution is
    valid in exact arithmetic -- unlike independent cumulative classifiers,
    which can cross. Numerical checks still apply at extreme parameter values.
    """

    name = "cumulative"

    def __init__(self, in_features, n_classes):
        super().__init__()
        self.n_classes = n_classes
        # column 0 is the free first threshold; the rest are raw gaps.
        self.transform = nn.Linear(in_features, n_classes - 1)

    def forward(self, features, *, validate=True):
        out = self.transform(features)
        return transformation_log_probs(out[:, 0], out[:, 1:], validate=validate)


def _normalize_log_weights(w, head, validate):
    """log p = w - logsumexp(w), with the package's nonfinite and normalization checks.

    `log_softmax` subtracts the maximum before adding log(sum(exp(w - max))).
    Computing w - logsumexp(w) instead adds that small term to the maximum first,
    where it is lost once |w| is large: two tied weights of 1e30 would then each
    receive probability one.
    """
    log_p = F.log_softmax(w, dim=1)
    if validate:
        if not torch.isfinite(log_p).all():
            raise FloatingPointError(f"{head} head produced nonfinite log probabilities.")
        assert_normalized(log_p)
    return log_p


def adjacent_log_probs(eta, validate=True):
    """Return (rows, K) log probabilities from K-1 adjacent-category logits.

    Column k-1 of `eta` holds log[P(Y = k+1) / P(Y = k)] for k = 1, ..., K-1, so

        log P(Y = k) = sum_{j<k} eta_j - log sum_m exp(sum_{j<m} eta_j).

    Every finite logit vector defines a valid distribution: normalization is a
    single log-sum-exp, and no ordering constraint has to be maintained.
    Accumulation and returned log probabilities use float64.
    """
    eta = eta.to(torch.float64)
    w = torch.cat([eta.new_zeros(len(eta), 1), eta.cumsum(dim=1)], dim=1)
    return _normalize_log_weights(w, "Adjacent-category", validate)


class AdjacentCategoryHead(nn.Module):
    """Adjacent-category logits with one shared score: proportional adjacent odds.

        log[P(Y = k+1 | x) / P(Y = k | x)] = beta_k + f(x),    k = 1, ..., K-1,

    so log P(Y = k | x) = c_k + (k - 1) f(x) - log Z(x), with c_k = sum_{j<k} beta_j.
    The log odds against the lowest category, c_k + (k - 1) f(x), are affine in
    the shared score; the log probabilities are not, since Z(x) depends on f(x)
    too, and d log P(Y = k | x) / d f(x) = k - E[Y | x] for ranks 1, ..., K.
    The conditional distribution is an exponential tilt of a fixed base
    distribution over ranks. Raising f(x) shifts it upward in the
    likelihood-ratio order, and hence stochastically, as under proportional
    odds; the shared effect acts on adjacent-category rather than cumulative
    log odds. This is the third classical ordinal family, beside the
    cumulative and the sequential (continuation-ratio) models.

    beta_1 is anchored at zero, because adding a constant to f(x) and
    subtracting it from every beta_k leaves the distribution unchanged. The
    intercepts need no ordering constraint. With boundary-specific weights in
    place of the shared score the model would be a reparameterized softmax: the
    shared score is what makes it a distinct, ordinal model.
    """

    name = "adjacent"

    def __init__(self, in_features, n_classes):
        super().__init__()
        self.n_classes = n_classes
        self.score = nn.Linear(in_features, 1)
        self.intercepts = nn.Parameter(torch.zeros(n_classes - 2))

    def latent_score(self, features):
        return self.score(features).squeeze(-1)

    def forward(self, features, *, validate=True):
        score = self.latent_score(features).to(torch.float64)
        beta = torch.cat([self.intercepts.new_zeros(1), self.intercepts]).to(torch.float64)
        return adjacent_log_probs(beta[None, :] + score[:, None], validate=validate)


def log_concave_log_probs(first_slope, raw_decrements, validate=True):
    """Return (rows, K) log probabilities that are concave in the category rank.

    With log weights w_1 = 0 and w_{k+1} = w_k + s_k, the slopes

        s_1 = first_slope,    s_k = s_{k-1} - softplus(raw_decrements[k-1]),

    never increase, so w is concave in k and log p = w - logsumexp(w) is a
    discrete log-concave distribution for every parameter value. A log-concave
    sequence is unimodal, so the distribution has a single mode (or two equal
    adjacent ones) and decays at least geometrically on either side of it.

    The slopes are formed as first_slope minus a running sum of nonnegative
    terms, which keeps them non-increasing under floating-point rounding too.
    Accumulation and returned log probabilities use float64.
    """
    return _normalize_log_weights(
        _concave_weights(first_slope, raw_decrements), "Log-concave", validate
    )


def _concave_weights(first_slope, raw_decrements):
    """(rows, K) float64 weights w_1 = 0, w_{k+1} = w_k + s_k with non-increasing s."""
    first = first_slope.to(torch.float64)[:, None]
    decrements = F.softplus(raw_decrements.to(torch.float64)).cumsum(dim=1)
    slopes = torch.cat([first, first - decrements], dim=1)
    return torch.cat([slopes.new_zeros(len(slopes), 1), slopes.cumsum(dim=1)], dim=1)


def s_concave_log_probs(first_slope, raw_decrements, shape, validate=True):
    """Return (rows, K) log probabilities of a discrete s-concave distribution, s < 0.

    With w the concave weights of `log_concave_log_probs`, shifted so that
    max_k w_k = 0, the category weights are

        q_k = (1 + s w_k)^(1/s),    log q_k = log1p(s w_k) / s,

    the Tsallis q-exponential of w. Because s < 0 and w <= 0, 1 + s w >= 1, so
    every weight is finite and positive. q^s = 1 + s w is convex in k, which is
    the definition of s-concavity for s < 0. log q is an increasing function of
    the concave w, so it keeps w's single mode: every distribution is unimodal.

    `shape` is s, a negative scalar or a (rows,) tensor. As s -> 0- the weights
    tend to exp(w), the log-concave head; more negative s admits heavier,
    polynomially decaying tails. For each fixed s the head reaches exactly the
    strictly s-concave distributions on the K ranks, and these classes grow as
    s decreases.
    """
    w = _concave_weights(first_slope, raw_decrements)
    w = w - w.max(dim=1, keepdim=True).values
    s = torch.as_tensor(shape, dtype=torch.float64, device=w.device)
    if validate and not (s < 0).all():
        raise ValueError("The s-concave shape parameter must be negative.")
    s = s.reshape(-1, 1) if s.ndim else s
    return _normalize_log_weights(torch.log1p(s * w) / s, "S-concave", validate)


class LogConcaveHead(nn.Module):
    """A unimodal head: each input gets a discrete log-concave category distribution.

    Category log probabilities are concave in the rank for every input and every
    parameter value, so each conditional distribution has a single mode and
    tails that decay at least geometrically. The K-1 outputs per row are the
    first log-probability slope (free) and K-2 raw decrements whose softplus is
    subtracted from successive slopes -- the same output count as the
    continuation and cumulative heads.

    This is the ORD-ACL model of Yamasaki (2022, "Unimodal likelihood models
    for ordinal data", TMLR) with softplus in place of exp. Both maps are onto
    (0, inf), so the representable distributions are the same: every strictly
    log-concave distribution on the K ranks.

    The structural assumption is shape, not a link function: the head cannot
    represent a conditionally bimodal outcome, such as polarized ratings.
    Log-concavity is stronger than unimodality ((0.60, 0.25, 0.15) is unimodal
    but not log-concave), so a comparison with the softmax control is a
    predictive comparison under that stronger restriction, not a direct test
    of unimodality. The family of distributions is closed under reversing the
    category order; a given network need not be, because reversal turns the
    first slope into a softplus of the outputs. It contains the binomial and
    Poisson shapes used by Beckham and Pal; the binomial needs decrements that
    vary with the rank but not with the input. It does not nest proportional
    odds, whose distributions can be bimodal when adjacent cutpoints are
    unevenly spaced.
    """

    name = "log_concave"

    def __init__(self, in_features, n_classes):
        super().__init__()
        self.n_classes = n_classes
        # column 0 is the first slope; the rest are raw decrements.
        self.transform = nn.Linear(in_features, n_classes - 1)

    def forward(self, features, *, validate=True):
        out = self.transform(features)
        return log_concave_log_probs(out[:, 0], out[:, 1:], validate=validate)


class SConcaveHead(nn.Module):
    """A unimodal head with a learned shape parameter: discrete s-concave distributions.

    The log-concave head generalized by one global shape parameter s < 0: each
    input gets the weights (1 + s w_k)^(1/s), where w is the input's concave
    log-concave weight sequence shifted to a maximum of zero. As s -> 0- this
    is the log-concave head; more negative s allows heavier, polynomially
    decaying tails, as when a sharp mode coexists with a floor of responses
    spread over every category. Every distribution stays unimodal.

    s is shared by all inputs, like the proportional-odds cutpoints, and is read
    from `shape`. It is a learned deformation, not an identified tail index: a
    distribution reachable at some s is reachable at every more negative s,
    with larger outputs, so several values can fit the same probabilities. It is
    s = -softplus(raw_shape) - 1e-12; the small offset keeps the q-exponential
    away from its 0/0 limit, and is far below any difference the likelihood can
    detect. raw_shape is a parameter of the head itself, so it is not
    weight-decayed. The K-1 per-row outputs are those of the log-concave head.
    """

    name = "s_concave"
    _SHAPE_OFFSET = 1e-12

    def __init__(self, in_features, n_classes):
        super().__init__()
        self.n_classes = n_classes
        self.transform = nn.Linear(in_features, n_classes - 1)
        # s starts at -softplus(-2), about -0.13: close to log-concave.
        self.raw_shape = nn.Parameter(torch.tensor(-2.0))

    @property
    def shape(self):
        """The fitted shape parameter s < 0, as a detached float64 scalar tensor."""
        return self._shape().detach()

    def _shape(self):
        return -F.softplus(self.raw_shape.to(torch.float64)) - self._SHAPE_OFFSET

    def forward(self, features, *, validate=True):
        out = self.transform(features)
        return s_concave_log_probs(out[:, 0], out[:, 1:], self._shape(), validate=validate)


HEADS: Mapping[str, type[nn.Module]] = MappingProxyType(
    {
        ProportionalOddsHead.name: ProportionalOddsHead,
        SoftmaxHead.name: SoftmaxHead,
        ContinuationHead.name: ContinuationHead,
        FlexibleCumulativeHead.name: FlexibleCumulativeHead,
        AdjacentCategoryHead.name: AdjacentCategoryHead,
        LogConcaveHead.name: LogConcaveHead,
        SConcaveHead.name: SConcaveHead,
        InterlacingHead.name: InterlacingHead,
    }
)
"""Head classes by name. Read-only: an explicit switch, not a plugin registry."""


def make_head(name: str, in_features: int, n_classes: int, **options: Any) -> nn.Module:
    """Construct a head by name; an explicit switch, not a plugin registry."""
    if name not in HEADS:
        raise ValueError(f"Unknown head {name!r}; choose from {sorted(HEADS)}.")
    head = HEADS[name]
    try:
        inspect.signature(head).bind(in_features, n_classes, **options)
    except TypeError as error:
        raise ValueError(
            f"Invalid head_options for the {name!r} head: {sorted(options)}. ({error})"
        ) from error
    return head(in_features, n_classes, **options)
