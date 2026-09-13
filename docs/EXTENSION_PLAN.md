# Extension plan: flexible ordinal regression

Status: proposed work, grounded in the current v0.1.0 package. This document does
not claim that the new methods or experiments have been implemented.

## 1. Objective

Measure when a meaningful category order improves probability prediction, and
identify whether a gain comes from the probability parameterization, the loss,
or the amount of parameter sharing. Preserve the small, readable implementation.

The first scientific comparison holds categorical negative log-likelihood (NLL)
fixed while changing the output head. A separate comparison holds the head fixed
while changing the loss. The package should expose these choices separately.

## 2. Current implementation to preserve

The six modules in `src/flexible_ordinal/` currently provide:

| Module | Existing behavior | Planned change |
| --- | --- | --- |
| `model.py` | MLP score, anchored cutpoints, stable ordered-logistic log probabilities | Compose a shared feature network with a selected probability head |
| `data.py` | Finite numeric inputs, explicit ordered labels | Preserve these contracts |
| `train.py` | CPU mini-batches, train-only scaling, exact NLL, validation early stopping | Select a loss without duplicating the loop |
| `predict.py` | Probabilities, CDF, mode/median labels, outcome sampling | Continue consuming normalized category log probabilities |
| `evaluate.py` | NLL, normalized RPS, accuracy, median rank MAE | Accept saved prediction arrays and add calibration summaries |
| `io.py` | Version-1 prediction checkpoint | Save head configuration; load old checkpoints explicitly |

The public `fit()` defaults must continue to mean the current proportional-odds
model trained with NLL. Mathematical labels are `1,...,K`; tensors use `0,...,K-1`.
Category order is always supplied explicitly. Outcome draws remain conditional
on point-estimated parameters, not Bayesian posterior draws or proper MI.

## 3. Minimal architecture

Add only two core modules initially:

| New module | Responsibility |
| --- | --- |
| `heads.py` | Small PyTorch modules mapping shared features to normalized category log probabilities |
| `losses.py` | NLL, cumulative binary cross-entropy, and ranked probability score |

Keep the existing `OrdinalModel` public name. Its implementation composes a
numeric scaler, an MLP feature map, and one head. A short explicit constructor
switch is sufficient. Do not introduce a plugin registry, custom trainer for
each method, or abstract hierarchy for hypothetical backends.

The common contract is:

```python
head(features)          # Tensor[batch, K] of category log probabilities
model(X)                # The same contract, after scaling and feature extraction
loss_fn(log_p, y_ranks)  # Scalar mean training objective
```

Use method-specific internal functions for stable likelihoods. CDF and survival
probabilities can be obtained from prefix and suffix sums of category
probabilities; their logarithms should use `logcumsumexp`, not `log(1 - cdf)`.
The existing stable ordered-logistic identity moves to `heads.py` and remains
covered by its current tests.

The proposed public extension is deliberately small:

```python
result = fit(
    X_train, y_train, X_valid, y_valid,
    classes=ordered_labels,
    head="proportional_odds",  # default; later: softmax, continuation, cumulative
    loss="nll",               # default; also cumulative_bce, rps
    hidden_dims=(32, 32),
    seed=42,
)
```

These keywords are planned; v0.1.0 does not yet accept them. Head choice and loss
choice should be stored in experiment records, rather than inferred from a
method nickname. Properties such as `latent_score` and `cutpoints` are specific
to heads that have them; generic training, evaluation, and prediction must not
require these properties.

## 4. Heads and objectives

| Head | Mathematical output | Initial objective | Purpose |
| --- | --- | --- | --- |
| `proportional_odds` | Shared scalar score and global ordered cutpoints | NLL | Existing reference |
| `softmax` | Unrestricted category logits followed by log-softmax | NLL | Multiclass control |
| `continuation` | Conditional continuation logits; products converted to class probabilities | NLL | CORN-style factorization |
| `cumulative` | Input-dependent ordered threshold logits | NLL | Flexible transformation model |
| `location_scale` | Shared location and positive scale, global cutpoints | NLL | Later intermediate restriction |
| `binomial` | Binomial distribution over class ranks | NLL | Later unimodality control |

The existing head plus `cumulative_bce` is a **constrained CORAL-style variant**.
It uses hard-ordered cutpoints throughout training, rather than reproducing the
original paper's independently parameterized biases and optimum-ordering result.
Do not implement a second nearly identical network called `CORALModel`.

For `continuation`, construct class log probabilities from log continuation and
log stopping probabilities. Applying the common categorical NLL is exactly the
unnormalized CORN conditional-subset likelihood, divided by batch row count.
It avoids a batch-dependent denominator equal to the number of eligible binary
tasks. Record this normalization difference from a literal CORN implementation.

For `cumulative`, predict one free first threshold logit and K-2 positive,
input-dependent gaps. Do not also estimate an unrestricted shift from the same
features: the decomposition would be unidentified. This is an ONTRAM-style
flexible cumulative head, not a reproduction of every published architecture.

For `location_scale`, fix the first finite cutpoint at zero and, for K >= 3, fix
the second at one; learn the score and scale functions and any remaining gaps.
This resolves both affine invariances. With K=2, a freely varying location and
scale cannot be separated by a single category probability; exclude that variant.

Independent cumulative sigmoid outputs can cross and do not satisfy the common
probability contract. Keep them as an optional research comparator outside the
core Predictor until a separately named projection/calibration procedure is
specified. Never silently clip negative category probabilities and renormalize.

## 5. Loss conventions and model selection

Implement three pure functions. Each returns a mean over original observations:

1. `nll`: negative log probability of the observed category.
2. `cumulative_bce`: average binary cross-entropy over the K-1 cumulative events,
   then average over rows.
3. `rps`: average squared error over the K-1 CDF boundaries, then over rows.

The threshold average prevents an arbitrary K-dependent scaling of the latter
two objectives. Record the convention because it interacts with regularization.
Losses may still have different scales; allow each method its own learning-rate
and penalty tuning within a comparable budget.

Keep validation NLL as the checkpoint-selection criterion in the primary
probability experiment, even when training uses cumulative BCE or RPS. Log
`train_objective`, `train_nll`, `valid_nll`, and `valid_rps` each epoch. Preserve
`best_epoch` and restoration of the lowest validation-NLL checkpoint. A separate
experiment may select on RPS, but must apply that selection rule to every method
and report it as a different experiment.

Do not apply class-balanced loss weights in the primary comparison. Such weights
generally change the probability target. Fixed positive boundary weights preserve
properness of cumulative scores, but are also unnecessary in the first release.

## 6. Phased implementation and acceptance criteria

### Phase A: one loop, two heads, three objectives

Extract the head, add `softmax`, and add the three losses. Preserve the default
public API and old probability predictions. Separate objective logging from
validation-NLL selection. Update checkpoints to format version 2 with head name,
head options, feature architecture, class order, scaler, and state dictionary.
Persist training settings in a separate experiment record.

Acceptance criteria:

- Existing mathematical and behavior tests remain valid after adapting imports.
- The proportional-odds default reproduces the v0.1.0 behavior under the same seed.
- A real version-1 checkpoint loads through an explicit key/config migration and
  reproduces its saved predictions; simply adding a version key is insufficient.
- Softmax NLL agrees with PyTorch cross-entropy on the same logits.
- Cumulative BCE agrees with direct binary losses on moderate logits; tail tests
  verify finite losses and gradients without probability clipping.
- RPS agrees with hand calculations; evaluation and training share its definition.

### Phase B: two flexible probability parameterizations

Add continuation and flexible cumulative heads. Reuse the same losses, trainer,
Predictor, and serialization code. Initialize shared features comparably across
heads and report the total parameter counts. Do not equate head expressiveness
with a guaranteed performance benefit.

Acceptance criteria:

- Each head produces normalized, nonnegative class probabilities.
- Direct conditional-subset CORN loss equals categorical NLL before the declared
  normalization; conditional masks use Y >= k, not all rows at every threshold.
- Continuation can reconstruct arbitrary strictly positive probability vectors.
- Flexible cumulative logits remain ordered for arbitrary features and parameters;
  known probability vectors can be reconstructed through inverse-CDF logits.
- Both heads have finite tested gradients and exact save/load prediction recovery.
- For K=2, every unrestricted binary head yields the same binary probability
  family. Under identical probabilities, NLL and cumulative BCE coincide; RPS
  becomes binary Brier loss and does not equal NLL.

### Phase C: controlled comparison

Add two small files under `benchmarks/`: `simulate.py` for known-probability data
and `compare.py` for paired experiments. This keeps research orchestration outside
the inference API. Use a small explicit configuration rather than a general
workflow framework. First implement a pilot; lock the protocol before larger runs.

Acceptance criteria:

- Data generation, splits, model initialization, and label permutations each have
  separately recorded random seeds.
- Every method sees the same rows, features, and validation/test splits.
- Probability columns are restored to the original class order before scoring.
- A reversal sanity check confirms the symmetric proportional-odds family is
  closed under reversing the class order; transformed parameters can verify the
  identity without requiring two optimizations to land at the same solution.
- The runner writes per-fit results and paired summaries, including failed fits.
- A tiny smoke experiment verifies bookkeeping; substantive conclusions require
  the independently repeated benchmark specified below.

### Phase D: targeted extensions

Add location-scale and binomial heads only after the primary comparison works.
Their value is testing particular structural assumptions. Bayesian fitting,
group dependence, tree backends, and automatic categorical feature processing
are separate projects and are not prerequisites for the first comparison.

## 7. Benchmark design

### Prespecified contrasts

| Contrast | What changes | Interpretation |
| --- | --- | --- |
| PO/NLL versus softmax/NLL | Probability head | Overall gain from shared ordinal structure |
| PO/NLL versus PO/cumulative BCE | Loss | CORAL-style objective effect |
| PO/NLL versus PO/RPS | Loss | Cumulative squared-score effect |
| Softmax/NLL versus softmax/RPS | Loss with unrestricted probabilities | Ordinal loss without a shared-score restriction |
| PO/NLL versus cumulative/NLL | Threshold flexibility | Cost or benefit of global cutpoint gaps |
| PO/NLL versus continuation/NLL | Factorization and sharing | Shared-score versus sequential conditional model |
| Correct-order PO versus permuted-order PO | Meaningful ordering, at identical capacity | Whether that ordering helps this architecture |

The primary order controls use NLL, which is invariant to relabeling after mapping
probabilities back. Use multiple fixed permutations, excluding identity and
reversal; do not shuffle observations or choose the best permutation on the test
set. Average permutation results within each independent dataset before forming
uncertainty intervals. K=2 is a sanity case, not evidence of an ordinal advantage.

### Simulation families

Use nonlinear shared scores and retain the true probability vector for each row.

1. **PO truth:** logistic latent noise, a nonlinear score, and global cutpoints.
2. **Location-scale truth:** the same score with scale
   `exp(lambda * tanh(x_5))`; lambda=0 recovers PO truth.
3. **Varying-gap truth:** a free first threshold logit and positive gaps
   `softplus(rho_k + lambda * g_k(x))`; lambda=0 recovers constant gaps.
4. **Category-specific truth:** unrelated nonlinear softmax logits. This removes
   deliberately built-in shared ordinal structure; it is still a valid ordered
   categorical distribution once labels are given an order.

For a pilot use K=5, training n in {500, 2000}, and PO versus one non-PO setting.
After validating the runner, a proposed full grid is K in {3, 5, 10}, training n
in {300, 1000, 3000, 10000}, and departure strength in {0, 0.5, 1} where relevant.
Start with 20 independent dataset repetitions and inspect Monte Carlo uncertainty
before fixing the final repetition count. Three initialization seeds per fit and
up to five distinct nontrivial order permutations are reasonable initial controls;
use all four eligible permutations when K=3. Average these within dataset. These
counts are proposed budgets, not completed experiments.

Choose cutpoints/intercepts from a fixed, independent calibration population to
set desired marginal class frequencies. Never estimate them from the held-out
test rows. Study class imbalance after the initial balanced comparison. Specify
how missing training categories are handled in advance; record and report such
replicates rather than silently dropping categories or redrawing until success.

### Fairness and reporting

Use the same feature-network family for all heads and comparable tuning budgets.
Tune each method on validation data. Report parameter count, best epoch, runtime,
and configuration. A smaller or equally sized multiclass control helps separate
compression from meaningful ordering; equal parameter count alone does not equal
equal effective complexity. Do not claim gains from PO/NLL versus softmax/RPS
isolate either head or loss.

Primary outcomes are held-out NLL and, on simulated data, expected KL divergence
from known truth estimated over a common test covariate sample. Secondary outcomes
are normalized RPS, accuracy using the mode, rank MAE using the median, and
per-boundary calibration curves with bin counts. Class-specific calibration is
needed as well: good cumulative scores do not ensure precise rare-class mass.

Define positive gains as baseline risk minus correctly ordered model risk. Plot
paired gains against training sample size, separately by departure from PO.
Compute intervals over independent datasets, not over every test row, seed, or
permutation as if those were independent experiments. On real data, preserve
group/time structure and use an appropriate resampling unit; overlapping folds
do not provide independent replicates.

Save split indices, original label order, each permutation, configurations,
library versions, per-epoch histories, prediction log probabilities, and metrics.
The claim to evaluate is finite-sample benefit under useful sharing, not universal
dominance over multiclass classification.

## 8. Mathematical companion and references

`docs/ordinal_methods.tex` is a self-contained methods note with an embedded
bibliography. Compile from this package directory using:

```bash
mkdir -p output/pdf
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=output/pdf docs/ordinal_methods.tex
pdflatex -interaction=nonstopmode -halt-on-error -output-directory=output/pdf docs/ordinal_methods.tex
```

It derives the heads and objectives in the notation Y_i*, f_theta(x_i), and
alpha_k, and distinguishes validity, proportional odds, unimodality, and
posterior uncertainty. The standalone `.tex` needs no `.bib` file or images.

- [CORAL](https://arxiv.org/abs/1901.07884)
- [CORN](https://arxiv.org/abs/2111.08851)
- [ONTRAM](https://arxiv.org/abs/2010.08376)
- [Unimodal neural outputs](https://proceedings.mlr.press/v70/beckham17a.html)
- [Cumulative squared loss](https://arxiv.org/abs/1611.05916)
- [Proper scoring rules](https://sites.stat.washington.edu/raftery/Research/PDF/Gneiting2007jasa.pdf)
