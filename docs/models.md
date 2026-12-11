# Models and training objectives

[← README](../README.md) · [Documentation index](README.md)

A fitted model is a shared feature network followed by one **probability head**.
The head determines the probability model; the **loss** determines how that model
is fitted. Any head can be combined with any loss. The exact parameterizations,
identification constraints, and numerical identities are derived in the methods
note ([PDF](https://github.com/aaronjdanielson/flexible-ordinal/releases/latest/download/ordinal_methods.pdf),
[LaTeX source](ordinal_methods.tex)).

## Notation

Let the mathematical category ranks be $Y\in\lbrace 1,\ldots,K\rbrace$, listed in
their meaningful order, with

$$
p_k(x)=P(Y=k\mid x),\qquad C_k(x)=\sum_{j=1}^{k}p_j(x).
$$

Every head returns the category log probabilities $\log p_k(x)$ as a tensor of
shape `(rows, K)`. Internally, categories are stored as zero-based positions in
the declared `classes` order; the numerical values of the labels are never used.

## Probability heads

Pass one of these names as `head=` to `fit()`.

| `head=` | Class in `flexible_ordinal.heads` | Probability model | Structural assumption | Name in the reports |
| --- | --- | --- | --- | --- |
| `proportional_odds` (default) | `ProportionalOddsHead` | Logistic CDF with a shared nonlinear score and global ordered cutpoints | All cumulative logits share the same covariate effect | PO |
| `cumulative` | `FlexibleCumulativeHead` | Transformation model with an input-dependent first threshold and positive input-dependent gaps | Cumulative probabilities cannot cross | ONTRAM-style |
| `continuation` | `ContinuationHead` | Sequence of conditional continuation probabilities | Category probabilities follow a sequential factorization | CORN-style |
| `adjacent` | `AdjacentCategoryHead` | Adjacent-category logits with a shared nonlinear score and global intercepts | All adjacent-category log odds share the same covariate effect | — |
| `log_concave` | `LogConcaveHead` | Category log probabilities concave in the rank, with input-dependent shape | Every conditional distribution is unimodal (log-concave) | — |
| `softmax` | `SoftmaxHead` | Multiclass logits normalized by softmax | No explicit ordering constraint | softmax |

`flexible_ordinal.HEADS` maps each name to its class.

### Proportional odds

The default model uses

$$
C_k(x)=\sigma\left(\alpha_k-f_\theta(x)\right),
\qquad k=1,\ldots,K-1,
$$

where $f_\theta$ is a scalar score computed from the shared features. The first
finite cutpoint is anchored at $\alpha_1=0$; later gaps are positive (softplus of
free parameters), so the cutpoints are ordered throughout training, not only at
an optimum. The logistic scale is fixed. These constraints identify the latent
location and scale. A nonlinear $f_\theta$ still imposes proportional odds.

Category log probabilities are computed with a cancellation-free identity: for
neighboring logits $a<b$ with gap $b-a=\operatorname{softplus}(\rho)$,

$$
\log\left[\sigma(b)-\sigma(a)\right]
=\log\sigma(b)+\log\sigma(-a)+\log\sigma(\rho).
$$

This stays accurate for tiny gaps and extreme scores. The computation runs in
float64, and the result is checked to sum to one rather than being clipped or
renormalized. A `ProportionalOddsHead` exposes `cutpoints` (in float64), and the
model exposes `latent_score(X)` for this head and the adjacent-category head;
other heads do not define these.

### Flexible cumulative (ONTRAM-style)

The cumulative head predicts a free first threshold $h(1,x)=a(x)$ and positive
input-dependent gaps,
$h(k,x)=h(k-1,x)+\operatorname{softplus}(g_k(x))$, with
$C_k(x)=\sigma(h(k,x))$. Thresholds are ordered for every row and every
parameter value, so the distribution is valid in exact arithmetic. Proportional
odds is the special case with constant gaps. The first threshold is deliberately
unconstrained: anchoring it would force $C_1=1/2$ for every row, and adding a
separate feature-dependent shift would make the decomposition unidentified.

### Continuation (CORN-style)

The continuation head predicts $K-1$ logits for
$r_k(x)=P(Y>k\mid Y\geq k, x)$ and combines them by the chain rule,

$$
p_k(x)=\left(1-r_k(x)\right)\prod_{j<k}r_j(x),\qquad
p_K(x)=\prod_{j<K}r_j(x).
$$

All terms are accumulated in log space, so every finite logit vector yields a
normalized distribution without an ordering constraint. The boundaries have
separate final weights, so a feature may act differently at every boundary.

### Adjacent category

The adjacent-category head models the log odds of each category against the one
below it, with one shared score:

$$
\log\frac{p_{k+1}(x)}{p_k(x)}=\beta_k+f_\theta(x),\qquad k=1,\ldots,K-1,
$$

so that $\log p_k(x)=c_k+(k-1)f_\theta(x)-\log Z(x)$ with
$c_k=\sum_{j<k}\beta_j$. Each category's log probability is linear in the score,
with slope equal to its rank: the conditional distribution is an exponential
tilt of a fixed base distribution over the ranks. A larger score therefore makes
the outcome larger in the likelihood-ratio order, and hence stochastically
larger, as under proportional odds; the difference is that the shared effect
acts on adjacent-category log odds instead of cumulative ones. This completes
the three classical ordinal families: cumulative (`proportional_odds`),
sequential (`continuation`), and adjacent-category.

$\beta_1$ is anchored at zero, because adding a constant to $f_\theta$ and to every
$\beta_k$ leaves the distribution unchanged. The intercepts need no ordering
constraint: any values give a valid distribution, normalized by a single
log-sum-exp. Like the proportional-odds cutpoint gaps, the intercepts are not
weight-decayed. With boundary-specific weights in place of the shared score the
model would be a reparameterized softmax, so the shared score is what makes it
an ordinal model.

### Log-concave (unimodal)

The log-concave head gives every input its own discrete log-concave distribution:
the category log probabilities are concave in the rank. It predicts $K-1$ values
per row, a first slope $s_1(x)$ and raw decrements $r_k(x)$, and builds

$$
s_k(x)=s_{k-1}(x)-\operatorname{softplus}\left(r_k(x)\right),\qquad
w_1=0,\quad w_{k+1}=w_k+s_k,\qquad
\log p_k(x)=w_k-\log\sum_{m}e^{w_m}.
$$

The slopes never increase, so log-concavity holds for every parameter value, and
a log-concave sequence is unimodal: each conditional distribution has a single
mode (or two equal adjacent ones) and decays at least geometrically on either
side of it. The structural assumption is about shape rather than a link
function:

- It cannot represent a conditionally bimodal outcome, such as polarized ratings
  with mass at both ends. Comparing it with the `softmax` control on validation
  NLL tests unimodality directly.
- The binomial distributions on the ranks are the special case with constant
  outputs, so a binomial head is a restricted version of this one.
- The family is closed under reversing the category order.
- It does not nest proportional odds, whose distributions can be bimodal when
  adjacent cutpoints are unevenly spaced, so the two heads are not ordered by
  flexibility.

It uses the same number of outputs per row as the continuation and cumulative
heads.

### Softmax

The softmax head is the unrestricted multiclass control. It uses the category
order only through the loss (if an ordinal loss is chosen) and through
evaluation.

## Training objectives

Pass one of these names as `loss=` to `fit()`. All six heads support all three
losses. `flexible_ordinal.LOSSES` maps each name to its function.

| `loss=` | Per-observation objective |
| --- | --- |
| `nll` (default) | $-\log p_y(x)$ |
| `cumulative_bce` | Mean binary cross-entropy for the events $Y\leq k$, over the $K-1$ boundaries |
| `rps` | $\frac{1}{K-1}\sum_{k=1}^{K-1}\left(C_k(x)-\mathbf{1}[y\leq k]\right)^2$ |

The training objective is averaged over observations. The two cumulative
objectives average over the $K-1$ boundaries before averaging over rows, so they
are not scaled by $K$ relative to the categorical NLL. That convention interacts
with the strength of weight decay. Cumulative quantities use `logcumsumexp` in
both directions rather than `log(1 - cdf)`, so tail boundaries keep finite values
and gradients without probability clipping.

**Checkpoint selection always uses validation NLL**, including when training
uses cumulative BCE or RPS, so that fits with different losses remain comparable
on the same probability score.

## Relation to published methods

The method names describe related implementations, not complete reproductions of
the original papers.

- **CORAL** ([Cao, Mirjalili and Raschka, 2020](https://arxiv.org/abs/1901.07884)).
  Proportional odds with `cumulative_bce` is a CORAL-style objective, with
  ordered cutpoints enforced throughout training and a mean over boundaries.
- **CORN** ([Shi, Cao and Raschka, 2023](https://arxiv.org/abs/2111.08851)).
  Continuation with `nll` uses CORN's conditional likelihood numerator but
  normalizes by observations rather than by the number of eligible binary tasks.
  Other losses with this head are not the original CORN objective.
- **ONTRAM** ([Kook, Herzog, Hothorn, Dürr and Sick, 2021](https://arxiv.org/abs/2010.08376v4)).
  The cumulative head is an ONTRAM-style complex-intercept model that uses
  softplus gaps in place of ONTRAM's exponential gaps, and does not implement the
  paper's interpretable additive components.
- **Adjacent-category logit models** ([Agresti, 2010](https://doi.org/10.1002/9780470594001),
  *Analysis of Ordinal Categorical Data*). The adjacent head is the classical
  model with parallel effects, with a neural score in place of a linear predictor.
- **Unimodal deep ordinal models.** [Beckham and Pal (2017)](https://arxiv.org/abs/1705.05278)
  use one-parameter binomial and Poisson outputs, which the log-concave head
  contains (binomial) or approximates; [Cardoso, Cruz and Albuquerque (2023)](https://arxiv.org/abs/2303.04547)
  constrain outputs to be unimodal, a weaker condition than log-concavity. The
  log-concave head draws on the statistics of log-concave estimation
  ([Samworth, 2018](https://doi.org/10.1214/18-STS666)).
- **Non-proportional odds.** N3POM ([Okuno and Harada, 2023](https://arxiv.org/abs/2303.17823))
  learns threshold-varying coefficient functions, a related way of relaxing
  proportional odds to the cumulative head.

The methods note also discusses proposed extensions (location–scale and
ordered-probit heads) that are not implemented.

## Custom heads and training loops

`OrdinalModel` is a standard `torch.nn.Module` whose `forward(X)` returns category
log probabilities. See [Custom training loops](user-guide.md#custom-training-loops)
in the user guide.
