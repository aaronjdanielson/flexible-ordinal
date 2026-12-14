"""The interlacing head: validity, the random-order identity, symmetry, separability."""

import itertools
import math

import numpy as np
import pytest
import torch

from flexible_ordinal import HEADS, OrdinalModel, Predictor, load, save
from flexible_ordinal.heads import continuation_log_probs, interlacing_log_probs


def _logits(rows, n_classes, scale=1.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(rows, n_classes - 1, generator=g, dtype=torch.float64) * scale


def _search(q, order, low, high):
    """Leaf probabilities of one gated binary search over categories low..high.

    The first boundary of `order` inside the interval splits it: the categories
    above boundary b (between b and b + 1, zero-based) are kept with probability q[b].
    """
    if low == high:
        return {low: 1.0}
    b = next(b for b in order if low <= b < high)
    lower = {k: (1 - q[b]) * v for k, v in _search(q, order, low, b).items()}
    upper = {k: q[b] * v for k, v in _search(q, order, b + 1, high).items()}
    return {**lower, **upper}


@pytest.mark.parametrize("n_classes", [2, 3, 5, 9])
@pytest.mark.parametrize("scale", [1.0, 20.0])
def test_arbitrary_logits_give_a_valid_distribution(n_classes, scale):
    log_p = interlacing_log_probs(_logits(128, n_classes, scale))
    assert log_p.shape == (128, n_classes)
    assert torch.isfinite(log_p).all() and (log_p <= 0).all()
    torch.testing.assert_close(log_p.exp().sum(1), torch.ones(128, dtype=torch.float64))


@pytest.mark.parametrize("n_classes", [2, 3, 4, 5, 6])
def test_it_averages_the_gated_search_over_every_split_order(n_classes):
    q = torch.rand(n_classes - 1, generator=torch.Generator().manual_seed(n_classes)).double()
    orders = list(itertools.permutations(range(n_classes - 1)))
    average = np.zeros(n_classes)
    for order in orders:
        for k, value in _search(q.tolist(), order, 0, n_classes - 1).items():
            average[k] += value / len(orders)
    np.testing.assert_allclose(
        interlacing_log_probs(torch.logit(q)[None]).exp()[0], average, rtol=1e-12
    )


def _gates_for(p):
    """Invert the head: z_j is the zero of sum_i p_i / (t - i) in the gap (j, j + 1)."""
    ranks = np.arange(1, len(p) + 1)
    gates = []
    for j in ranks[:-1]:
        low, high = j + 1e-15, j + 1 - 1e-15
        for _ in range(200):  # the sum decreases from +inf to -inf across the gap
            mid = (low + high) / 2
            low, high = (mid, high) if (p / (mid - ranks)).sum() > 0 else (low, mid)
        gates.append(j + 1 - (low + high) / 2)
    return np.array(gates)


def test_every_strictly_positive_distribution_has_a_gate_vector():
    target = np.random.default_rng(0).dirichlet([0.7] * 6, size=40)
    gates = torch.tensor(np.stack([_gates_for(p) for p in target]))
    assert ((gates > 0) & (gates < 1)).all()
    torch.testing.assert_close(
        interlacing_log_probs(torch.logit(gates)).exp(),
        torch.tensor(target),
        rtol=0,
        atol=1e-10,
    )


def test_reversing_the_categories_reverses_the_gates():
    z = _logits(64, 7, scale=2.0, seed=1)
    torch.testing.assert_close(interlacing_log_probs(z).flip(1), interlacing_log_probs(-z.flip(1)))


def test_the_mean_rank_is_one_plus_the_gates():
    z = _logits(64, 7, scale=2.0, seed=2)
    p = interlacing_log_probs(z).exp()
    ranks = torch.arange(1, 8, dtype=torch.float64)
    torch.testing.assert_close(p @ ranks, 1 + torch.sigmoid(z).sum(1))


def test_raising_a_gate_makes_the_outcome_stochastically_larger():
    z = _logits(32, 6, seed=3)
    cdf = interlacing_log_probs(z).exp().cumsum(1)[:, :-1]
    for j in range(5):
        raised = z.clone()
        raised[:, j] += 0.5
        assert (interlacing_log_probs(raised).exp().cumsum(1)[:, :-1] < cdf).all()


def test_two_categories_are_logistic_and_three_mix_both_continuation_directions():
    z = _logits(16, 2, seed=4)
    torch.testing.assert_close(
        interlacing_log_probs(z).exp(), torch.cat([torch.sigmoid(-z), torch.sigmoid(z)], 1)
    )
    # With three categories the two split orders are the forward chain, which
    # asks "above 1?" first, and the reverse chain, which asks "above 2?" first.
    z = _logits(16, 3, seed=5)
    forward = continuation_log_probs(z).exp()
    reverse = continuation_log_probs(-z.flip(1)).exp().flip(1)
    torch.testing.assert_close(interlacing_log_probs(z).exp(), (forward + reverse) / 2)


@pytest.mark.parametrize("n_classes", [3, 5, 8])
def test_equal_gates_give_a_beta_binomial(n_classes):
    q, n = 0.3, n_classes - 1
    k = np.arange(n_classes)
    log_beta = np.vectorize(lambda a, b: math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b))
    log_choose = np.vectorize(
        lambda m, r: math.lgamma(m + 1) - math.lgamma(r + 1) - math.lgamma(m - r + 1)
    )
    beta_binomial = np.exp(log_choose(n, k) + log_beta(k + q, n - k + 1 - q) - log_beta(q, 1 - q))
    z = torch.full((1, n), math.log(q / (1 - q)), dtype=torch.float64)
    np.testing.assert_allclose(interlacing_log_probs(z).exp()[0], beta_binomial, rtol=1e-12)


def test_zero_logits_give_a_u_shaped_distribution():
    p = interlacing_log_probs(torch.zeros(1, 4, dtype=torch.float64)).exp()[0]
    torch.testing.assert_close(p * 128, torch.tensor([35.0, 20, 18, 20, 35], dtype=torch.float64))


def test_the_log_likelihood_separates_by_boundary():
    """Each category's log probability is a sum of one function per gate logit."""
    z = _logits(1, 6, seed=6)[0]
    for k in range(6):
        hessian = torch.autograd.functional.hessian(
            lambda t, k=k: interlacing_log_probs(t[None])[0, k], z
        )
        torch.testing.assert_close(hessian, torch.diag(hessian.diagonal()), rtol=0, atol=0)


def test_the_laplace_precision_is_block_diagonal_by_boundary():
    rng = np.random.default_rng(7)
    X = rng.normal(size=(200, 2))
    y = np.digitize(X[:, 0] + rng.logistic(size=200), [-1.5, 0.0, 1.5])
    model = OrdinalModel(2, 4, (), head="interlacing")
    posterior = Predictor(model, (0, 1, 2, 3)).fit_laplace(X, y)
    L = posterior.precision_cholesky
    precision = L @ L.T
    # Packed order: logits.weight row by row (two weights per boundary), then the biases.
    boundary = torch.tensor([0, 0, 1, 1, 2, 2, 0, 1, 2])
    other = boundary[:, None] != boundary[None, :]
    assert precision[other].abs().max() < 1e-10 * precision.diagonal().max()


@pytest.mark.parametrize("magnitude", [1e8, 1e30, 1e300])
def test_normalization_and_gradients_hold_for_extreme_logits(magnitude):
    z = (_logits(8, 5, seed=8).sign() * magnitude).requires_grad_()
    log_p = interlacing_log_probs(z)
    torch.testing.assert_close(log_p.exp().sum(1), torch.ones(8, dtype=torch.float64))
    log_p[torch.arange(8), torch.arange(8) % 5].sum().backward()
    assert torch.isfinite(z.grad).all()


def test_nonfinite_output_is_reported():
    with pytest.raises(FloatingPointError, match="Interlacing head"):
        interlacing_log_probs(torch.tensor([[float("nan"), 0.0]], dtype=torch.float64))


def test_the_head_has_no_cutpoints_or_shared_score():
    model = OrdinalModel(3, 4, (8,), head="interlacing")
    assert not hasattr(model, "cutpoints")
    with pytest.raises(AttributeError, match="no shared scalar score"):
        model.latent_score(torch.zeros(2, 3))


def test_checkpoint_round_trips_the_interlacing_head(tmp_path):
    torch.manual_seed(0)
    predictor = Predictor(OrdinalModel(3, 5, (8,), head="interlacing"), (1, 2, 3, 4, 5))
    X = torch.randn(10, 3, generator=torch.Generator().manual_seed(3)).numpy()
    save(predictor, tmp_path / "interlacing.pt")
    restored = load(tmp_path / "interlacing.pt")
    assert restored.model.head_name == "interlacing"
    np.testing.assert_array_equal(restored.predict_log_proba(X), predictor.predict_log_proba(X))


def test_interlacing_is_registered():
    assert "interlacing" in HEADS
