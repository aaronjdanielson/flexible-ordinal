# Models and training objectives

[← README](../README.md) · [Documentation index](README.md)

A fitted model is a shared feature network followed by one **probability head**.
The head determines the probability model; the **loss** determines how that model
is fitted. Any head can be combined with any loss. The exact parameterizations,
identification constraints, and numerical identities are derived in the methods
note ([PDF](ordinal_methods.pdf),
[LaTeX source](ordinal_methods.tex)).

```mermaid
flowchart LR
    X["Numeric inputs"] --> S["Optional standardization"]
    C["Categorical inputs"] --> E["Learned embeddings"]
    S --> G["Optional feature gates"]
    E --> G
    G --> F["Built-in MLP or custom encoder"]
    F --> PO["proportional_odds"]
    F --> CU["cumulative"]
    F --> CO["continuation"]
    F --> AD["adjacent"]
    F --> LC["log_concave"]
    F --> SC["s_concave"]
    F --> IL["interlacing"]
    F --> SM["softmax"]
    PO --> P["Category log probabilities<br/>(n × K)"]
    CU --> P
    CO --> P
    AD --> P
    LC --> P
    SC --> P
    IL --> P
    SM --> P
    P --> L1["loss: nll"]
    P --> L2["loss: cumulative_bce"]
    P --> L3["loss: rps"]
```

## Feature network

The network replaces each categorical column with a learned vector and
optionally standardizes numeric columns. A selected input $j$ with scalar
or vector representation $z_j$ receives a learned gate
$\sigma(a_j)z_j$, with $a_j$ initialized at zero. Ungated inputs pass through
unchanged. The model concatenates the results in input column order and
passes them through the built-in MLP or a [custom PyTorch encoder](user-guide.md#using-a-custom-pytorch-encoder).
The chosen head maps the resulting feature vector to category log probabilities.

With `residual=True`, hidden layer $\ell$ of the built-in MLP computes

$$
h_{\ell+1} = S_\ell h_\ell + F_\ell(h_\ell).
$$

The first input $h_0$ is the concatenated, gated representation. The branch
$F_\ell$ applies a linear layer, optional normalization, activation and optional
dropout in that order. The shortcut $S_\ell$ is the identity for equal widths
and a learned linear map without a bias otherwise. The probability head
receives the final sum. See
[Configuring the feature network](user-guide.md#configuring-the-feature-network)
for a mixed-input example and the layer settings.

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
| `s_concave` | `SConcaveHead` | The log-concave head with one learned global shape parameter | Every conditional distribution is unimodal (s-concave) | — |
| `interlacing` | `InterlacingHead` | One gate per boundary in a binary search over the categories, averaged over random split orders | Category probabilities follow the averaged search, the same model in either category order | — |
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

**Initialization.** `fit` starts this head at the training category
frequencies. Let $\hat F_k$ be the share of training rows in categories
$1,\ldots,k$, weighted when `sample_weight` is given, and
$b_k=\operatorname{logit}\hat F_k$. The score layer's weights start at zero and
its bias at $-b_1$, and the cutpoints at $\alpha_k=b_k-b_1$, so
$C_k(x)=\sigma(b_k)=\hat F_k$ for every input. Training therefore begins at the
maximum-likelihood fit of the model without predictors, and the rest of the
network keeps its random initialization. With `frequency_init=False`, the score
layer keeps PyTorch's random initialization and the cutpoints start evenly
spaced, at $\alpha_k=(k-1)\log 2$. A directly constructed `OrdinalModel` also
has this random start, because `fit` applies the frequency start.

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

### Interlacing (sequential, without a direction)

The interlacing head predicts one gate $q_j(x)=\sigma(\eta_j(x))$ for each
boundary $j$, between categories $j$ and $j+1$. Read it as a search: start with
all categories, pick one of the remaining boundaries uniformly at random, keep
the categories above it with probability $q_j(x)$ and those below it otherwise,
and repeat until one category remains. A boundary uses the same gate whenever it
is picked. Averaging over the random order gives exactly

$$
p_k(x)=\prod_{j<k}\left(1-\frac{1-q_j}{k-j}\right)\prod_{j\geq k}\left(1-\frac{q_j}{j-k+1}\right)
=\frac{\prod_{j=1}^{K-1}\lvert k-j-1+q_j\rvert}{(k-1)!\,(K-k)!}.
$$

This is Kerov's transition measure of the interlacing sequence
$1<2-q_1<2<\cdots<K-q_{K-1}<K$, and the search is his interval shrinkage
process ([Kerov, 2003](https://doi.org/10.1090/mmono/219)).
[Romik (2004)](https://arxiv.org/abs/math/0303376) writes the product form.

- **No direction.** The continuation head asks "above 1? above 2? ..." from one
  end, so its forward and reverse versions are different models and can fit
  quite differently. Reversing the categories here replaces $q_j$ by
  $1-q_{K-j}$, which the final linear layer can represent, so both orders give
  the same family of models. For $K=3$ the head is an equal mixture of the
  forward and reverse continuation models with shared gates.
- **Full range and an additive mean.** Every finite logit vector gives a valid
  distribution, and every strictly positive distribution has exactly one gate
  vector. The mean rank is $E[Y\mid x]=1+\sum_j q_j(x)$, and raising any gate
  makes $Y$ stochastically larger. A gate is not the probability of an
  observable event: for $K=3$, $P(Y>1)=q_1+q_2(1-q_1)/2$.
- **Separable likelihood.** Each factor involves one gate, so $\log p_y$ is a
  sum of one term per boundary. Every observation informs every boundary: for
  a category $d\geq 1$ steps beyond the boundary's two neighbors, the gradient
  with respect to that boundary's logit is at most $1/(4d)$ in absolute value.
  With the encoder fixed and independent priors, the
  [Laplace posterior](#bayesian-heads) is block-diagonal by boundary.
- **Cautions.** Terms for categories far from a boundary are not concave in its
  logit, unlike the logistic terms of the continuation head. All-zero logits
  give a U-shaped distribution, $(35,20,18,20,35)/128$ for $K=5$, so weight
  decay or a prior that shrinks the logits toward zero shrinks toward that
  shape. With all gates equal to $q$, $Y-1$ is beta-binomial with $K-1$ trials
  and parameters $q$ and $1-q$.

### Adjacent category

The adjacent-category head models the log odds of each category against the one
below it, with one shared score:

$$
\log\frac{p_{k+1}(x)}{p_k(x)}=\beta_k+f_\theta(x),\qquad k=1,\ldots,K-1,
$$

so that $\log p_k(x)=c_k+(k-1)f_\theta(x)-\log Z(x)$ with
$c_k=\sum_{j<k}\beta_j$. The log odds against the lowest category,
$\log\{p_k(x)/p_1(x)\}=c_k+(k-1)f_\theta(x)$, are affine in the score with
slope $k-1$; the log probabilities themselves are not, because the normalizer
$Z(x)$ also depends on the score, and
$\partial\log p_k(x)/\partial f_\theta(x)=k-\mathbb{E}[Y\mid x]$ for ranks
$k=1,\ldots,K$. The conditional distribution is an exponential tilt of a fixed
base distribution over the ranks. A larger score therefore makes
the outcome larger in the likelihood-ratio order, and hence stochastically
larger, as under proportional odds; the difference is that the shared effect
acts on adjacent-category log odds instead of cumulative ones. This completes
the three classical ordinal families: cumulative (`proportional_odds`),
sequential (`continuation`), and adjacent-category.

$\beta_1$ is anchored at zero, because adding a constant to $f_\theta$ and
subtracting it from every $\beta_k$ leaves the distribution unchanged. The intercepts need no ordering
constraint: any values give a valid distribution, normalized by a single
log-sum-exp. Like the proportional-odds cutpoint gaps, the intercepts are not
weight-decayed. With boundary-specific weights in place of the shared score the
model would be a reparameterized softmax, so the shared score is what makes it
an ordinal model.

**Initialization.** As with proportional odds, `fit` starts this head at the
training category frequencies. Let $\hat n_k$ be the (weighted) training count
of category $k$ and $r_k=\log(\hat n_{k+1}/\hat n_k)$. The score layer's
weights start at zero and its bias at $r_1$, and the intercepts at
$\beta_k=r_k-r_1$, so every adjacent log ratio equals $r_k$ and
$p_k(x)=\hat n_k/\sum_j\hat n_j$ for every input. Training therefore begins
at the maximum-likelihood fit of the model without predictors, rather than at
equal probabilities. With `frequency_init=False`, the score layer keeps
PyTorch's random initialization and the intercepts start at zero.

### Log-concave (unimodal)

The log-concave head gives every input its own discrete log-concave distribution:
the category log probabilities are concave in the rank. It predicts $K-1$ values
per row, a first slope $s_1(x)$ and raw decrements $r_k(x)$, and builds

$$
s_k(x)=s_{k-1}(x)-\operatorname{softplus}\left(r_k(x)\right),\qquad
w_1=0,\quad w_{k+1}=w_k+s_k,\qquad
\log p_k(x)=w_k-\log\sum_{m}e^{w_m}.
$$

This is the ORD-ACL model of [Yamasaki (2022)](https://openreview.net/forum?id=1l0sClLiPc),
with softplus in place of the exponential map. Both maps are onto $(0,\infty)$,
so the two parameterizations reach the same distributions: every strictly
log-concave distribution on the $K$ ranks. Yamasaki characterizes them by
non-increasing ratios $p_{k+1}/p_k$, which is the same condition; this package
states it as log-concavity.

The slopes never increase, so log-concavity holds for every parameter value, and
a log-concave sequence is unimodal: each conditional distribution has a single
mode (or two equal adjacent ones) and decays at least geometrically on either
side of it. The structural assumption is about shape rather than a link
function:

- It cannot represent a conditionally bimodal outcome, such as polarized ratings
  with mass at both ends. Log-concavity is also stronger than unimodality:
  $(0.60, 0.25, 0.15)$ is unimodal but not log-concave, because
  $0.25^2<0.60\times0.15$. Comparing the head with the `softmax` control on
  validation NLL is therefore a predictive comparison under a stronger shape
  restriction, not a direct test of unimodality, and it also reflects
  differences in parameterization and optimization.
- The binomial distributions on the ranks are the special case with
  $s_1=\log(K-1)+\operatorname{logit}\pi$ and decrements
  $\log\{(K-k+1)k/((k-1)(K-k))\}$. These decrements vary with $k$ but not with
  $x$ or $\pi$, so a binomial head is a restricted version of this one.
  Decrements that are equal for every $k$ give a discrete normal shape
  instead, with log probabilities quadratic in the rank.
- The family of distributions is closed under reversing the category order.
  A given network need not be: reversal maps the first slope to minus the last
  slope, a softplus of the outputs, so with `hidden_dims=()`, whose outputs are
  affine in the features, the reversed fit is generally not representable.
- It does not nest proportional odds, whose distributions can be bimodal when
  adjacent cutpoints are unevenly spaced, so the two heads are not ordered by
  flexibility.

It uses the same number of outputs per row as the continuation and cumulative
heads.

### S-concave (unimodal with a learned shape parameter)

The s-concave head relaxes log-concavity by one global parameter. It builds the
same concave sequence $w_k(x)$ as the log-concave head, shifts it so that
$\max_k w_k(x)=0$, and sets

$$
q_k(x)=\left(1+\gamma\,w_k(x)\right)^{1/\gamma},\qquad
p_k(x)=q_k(x)\Big/\sum_m q_m(x),\qquad \gamma<0.
$$

The shape parameter $\gamma$ is the $s$ of s-concavity, written $\gamma$ here
because $s_k$ already names the slopes. It is shared by every input, learned
with the network, read from `model.head.shape`, and not weight-decayed. The map
$(1+\gamma w)^{1/\gamma}$ is the Tsallis $q$-exponential, the same deformation
of $\exp$ used by the $t$-logistic and bi-tempered losses.

- **Shape guarantee.** $p_k^{\gamma}$ is convex in $k$, which is the definition
  of s-concavity for $\gamma<0$, and every distribution is unimodal.
- **Nesting.** As $\gamma\to 0$ the weights tend to $e^{w_k}$, the log-concave
  head. For a fixed $\gamma$, the head reaches exactly the strictly
  $\gamma$-concave distributions, and these classes grow as $\gamma$
  decreases. A smaller $\gamma$ allows tails that decay polynomially rather
  than geometrically, such as a sharp mode with a floor of responses spread
  over every category.
- **Practical reach.** Every strictly unimodal distribution is $\gamma$-concave
  for some $\gamma$. Shapes far from log-concave, however, need very negative
  $\gamma$ and very large network outputs, so the head is best read as
  log-concave with heavier tails, not as an unrestricted unimodal model.
- **Interpreting $\gamma$.** The fitted $\gamma$ is a learned deformation, not
  an identified tail index of the population. For a positive probability vector,
  let $q_k=p_k/\max_j p_j$. Whenever $q^{\gamma}$ is strictly convex in $k$, the
  weights $w_k=(q_k^{\gamma}-1)/\gamma$ are concave and reproduce $p$ exactly,
  and that remains true for every more negative $\gamma$. Several values of
  $\gamma$ can therefore fit the same distributions, with larger outputs for
  more negative values; the network, its initialization and weight decay
  influence which one training settles on. The head can still predict well
  when $\gamma$ is not identified.
- Like the log-concave head, it cannot represent a polarized or bimodal
  outcome, and its family, but not necessarily a given network, is closed
  under reversing the category order.

The head uses $K-1$ outputs per row plus the single global $\gamma$.

### Softmax

The softmax head is the unrestricted multiclass control. It uses the category
order only through the loss (if an ordinal loss is chosen) and through
evaluation.

## Training objectives

Pass one of these names as `loss=` to `fit()`. All eight heads support all three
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

## Bayesian heads

With `laplace=True`, the ordinary fit first selects an encoder and a head.
The package then freezes the entire feature transformation, including
embeddings, gates and normalization statistics. Write $z_i$ for its output.
The conditional model is

$$
\beta \sim \mathcal N(0,\tau^2 I), \qquad
Y_i\mid \beta,z_i \sim \operatorname{Categorical}(p_\beta(z_i)).
$$

Here $\beta$ stacks **all unconstrained parameters of the head**. For
proportional odds this includes the score weights, bias and raw gaps.
Each sampled vector passes through the same softplus transformation as the
point head, so the first cutpoint remains anchored and all gaps remain
positive in exact arithmetic. The prior on raw gaps induces a non-Gaussian
prior on cutpoints. The scale $\tau$ defaults to 1; a sensible value depends
on the scale of the encoded features, so check how sensitive results are to it.

The package starts from the selected point head and minimizes

$$
U(\beta)=-\sum_{i\in\mathrm{train}} w_i \log p_{\beta,y_i}(z_i)
+\frac{\|\beta\|_2^2}{2\tau^2}.
$$

The weights default to one. With supplied weights, rows of zero weight are
left out and $w_i$ is the supplied value divided by the mean over the
remaining training rows. This defines a power likelihood.
The sum preserves the scale of evidence relative to the prior even when
the point fit used a different loss. Neither the first-stage weight decay
nor the validation rows contribute additional terms.

Let $\hat\beta$ be the local posterior mode and
$H=\nabla^2 U(\hat\beta)=LL^\top$ the observed posterior precision. The
package computes the full Hessian by automatic differentiation in float64.
Given independent standard normals $\epsilon_d$, the draws

$$
\beta_d=\hat\beta+L^{-\top}\epsilon_d
\quad\text{follow}\quad \mathcal N(\hat\beta,H^{-1}).
$$

The fit checks stationarity and positive definiteness. Curvature can be
unreliable for `s_concave` when two categories tie for the maximum in its
weight transformation. In that case the fit raises an error. No diagonal
approximation or extra regularization is silently substituted.

To approximate the joint predictive distribution of a group, draw
**one head for the whole group** in each simulation. Conditional on this
head, draw a label independently for each row. For a count of top-category
ratings, let $q_i(\beta)=p_{\beta,K}(z_i)$. Its posterior predictive variance
splits into two parts,

$$
\operatorname{Var}(C \mid D)
=\mathbb E_\beta\!\left[\sum_i q_i(\beta)(1-q_i(\beta))\right]
 + \operatorname{Var}_\beta\!\left(\sum_i q_i(\beta)\right).
$$

The first term describes outcome noise. The second describes uncertainty
in the shared head. The implementation preserves both when splitting inputs
into batches. This approximation conditions on the encoder and model selection.
It gives no uncertainty for those choices and cannot capture multiple modes.
Because the encoder was fitted to the same training rows, the intervals
understate the total uncertainty.
A mixture of unimodal head predictions can itself have more than one mode.
See the [sampling example](user-guide.md#bayesian-heads-and-posterior-prediction).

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
- **ORD-ACL** ([Yamasaki, 2022](https://openreview.net/forum?id=1l0sClLiPc),
  *Unimodal likelihood models for ordinal data*, TMLR). The log-concave head is
  ORD-ACL with softplus in place of exp. Yamasaki shows that the model reaches
  exactly the distributions with non-increasing adjacent ratios and that it
  contains the binomial. The log-concavity framing, closure under order
  reversal, and non-nesting of proportional odds are stated here.
- **Unimodal deep ordinal models.** [Beckham and Pal (2017)](https://arxiv.org/abs/1705.05278)
  use one-parameter binomial and Poisson outputs, with an optional temperature.
  Both are log-concave, so the log-concave head contains them.
  [Cardoso, Cruz and Albuquerque (2025)](https://doi.org/10.1109/TAI.2025.3549740) and
  COPOC ([Dey, Merugu and Kaveri, 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/029f699912bf3db747fe110948cc6169-Abstract.html))
  constrain outputs to be unimodal, which is weaker than log-concavity.
- **Discrete log-concave estimation.** Without covariates, the same class of
  distributions is the target of the discrete log-concave maximum-likelihood
  estimator ([Balabdaoui, Jankowski, Rufibach and Pavlides, 2013](https://arxiv.org/abs/1107.3904)).
  That estimator also writes the log probabilities as a sum of negative slope
  changes. See [Samworth (2018)](https://doi.org/10.1214/18-STS666) for a review
  of log-concave estimation.
- **s-concave estimation and deformed exponentials.** s-concave densities are
  studied without covariates and with a fixed $s$ in continuous statistics
  ([Seregin and Wellner, 2010](https://doi.org/10.1214/10-AOS840);
  [Koenker and Mizera, 2010](https://doi.org/10.1214/10-AOS814);
  [Han and Wellner, 2016](https://doi.org/10.1214/15-AOS1408)). The same
  $q$-exponential appears in nominal classification losses with heavier tails
  ([Ding and Vishwanathan, 2010](https://papers.nips.cc/paper_files/paper/2010/hash/96da2f590cd7246bbde0051047b0d6f7-Abstract.html);
  [Amid, Warmuth, Anil and Koren, 2019](https://arxiv.org/abs/1906.03361)). The
  `s_concave` head combines these as a covariate-dependent likelihood on ordered
  categories, with $\gamma$ learned. We have not found that combination
  published, but every ingredient is.
- **Non-proportional odds.** N3POM ([Okuno and Harada, 2023](https://arxiv.org/abs/2303.17823))
  learns threshold-varying coefficient functions, a related way of relaxing
  proportional odds to the cumulative head.
- **Kerov's transition measure.** The interlacing head's probabilities, their
  product form, the one-to-one map onto positive distributions, the mean, and
  the random search all come from [Kerov (2003)](https://doi.org/10.1090/mmono/219)
  and [Romik (2004)](https://arxiv.org/abs/math/0303376). The head uses the
  gates as covariate-dependent parameters of a likelihood, a use we have not
  found published.
- **Random binary search and nested dichotomies.** The BOS distribution
  ([Biernacki and Jacques, 2016](https://doi.org/10.1007/s11222-015-9585-2))
  also generates ordinal data by a random binary search, but it splits at a
  category, has two global parameters, and takes no covariates. Ensembles of
  nested dichotomies ([Frank and Kramer, 2004](https://doi.org/10.1145/1015330.1015363);
  ordinal version by [Hühn and Hüllermeier, 2008](https://doi.org/10.1504/IJDMMM.2008.022537))
  average over randomly drawn class trees, but train a separate classifier for
  every node and average by sampling. [Rotenberg, Faria and Caffo (2026)](https://arxiv.org/abs/2603.17278)
  reuse one classifier per threshold within a single fixed tree.
- **Last-layer Laplace approximations.** The Laplace approximation for neural
  networks goes back to [MacKay (1992)](https://doi.org/10.1162/neco.1992.4.3.448).
  Applying it only to the last layer, with the rest of the network fixed, is
  studied by [Kristiadi, Hein and Hennig (2020)](https://arxiv.org/abs/2002.10118)
  and [Daxberger et al. (2021)](https://arxiv.org/abs/2106.14806).
  `laplace=True` uses this last-layer form for the ordinal heads, with the
  full Hessian in each head's raw parameters.

The methods note also discusses proposed extensions (location–scale and
ordered-probit heads) that are not implemented.

## Custom heads and training loops

`OrdinalModel` is a standard `torch.nn.Module` whose `forward(X)` returns category
log probabilities. See [Custom training loops](user-guide.md#custom-training-loops-and-encoders)
in the user guide.
