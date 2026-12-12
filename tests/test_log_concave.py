"""The log-concave head: validity, the shape guarantee, and what the family contains."""

import math

import pytest
import torch
from torch.nn import functional as F

from flexible_ordinal import HEADS, OrdinalModel, Predictor, load, save
from flexible_ordinal.heads import log_concave_log_probs


def _parameters(rows, n_classes, scale=1.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = torch.randn(rows, n_classes - 1, generator=g, dtype=torch.float64) * scale
    return out[:, 0], out[:, 1:]


def _inverse_softplus(y):
    return torch.log(torch.expm1(y))


def _parameters_for(log_p):
    """Head parameters reproducing a strictly log-concave distribution exactly."""
    slopes = log_p.diff(dim=1)
    decrements = slopes[:, :-1] - slopes[:, 1:]
    assert (decrements > 0).all(), "target is not strictly log-concave"
    return slopes[:, 0], _inverse_softplus(decrements)


def _binomial_log_pmf(n, prob):
    return torch.tensor(
        [
            math.log(math.comb(n, r)) + r * math.log(prob) + (n - r) * math.log1p(-prob)
            for r in range(n + 1)
        ],
        dtype=torch.float64,
    )


@pytest.mark.parametrize("n_classes", [2, 3, 5, 9])
@pytest.mark.parametrize("scale", [1.0, 20.0])
def test_arbitrary_parameters_give_a_valid_distribution(n_classes, scale):
    log_p = log_concave_log_probs(*_parameters(128, n_classes, scale))
    assert log_p.shape == (128, n_classes)
    assert torch.isfinite(log_p).all() and (log_p <= 0).all()
    torch.testing.assert_close(log_p.exp().sum(1), torch.ones(128, dtype=torch.float64))


@pytest.mark.parametrize("scale", [1.0, 20.0, 1e6])
def test_every_distribution_is_log_concave_and_unimodal(scale):
    log_p = log_concave_log_probs(*_parameters(512, 9, scale, seed=1))
    second = log_p.diff(n=2, dim=1)
    assert (second <= 1e-9 * (1 + log_p.abs().max())).all()
    # Unimodal: probabilities never rise again after they have fallen.
    steps = torch.sign(log_p.exp().diff(dim=1))
    fell = torch.cummax((steps < 0).int(), dim=1).values.bool()
    assert not (fell & (steps > 0)).any()


def test_it_reconstructs_any_strictly_log_concave_distribution():
    g = torch.Generator().manual_seed(4)
    slopes = torch.sort(torch.randn(64, 6, generator=g, dtype=torch.float64) * 2, descending=True)
    w = torch.cat([torch.zeros(64, 1, dtype=torch.float64), slopes.values.cumsum(1)], 1)
    target = w - w.logsumexp(1, keepdim=True)
    torch.testing.assert_close(log_concave_log_probs(*_parameters_for(target)), target)


@pytest.mark.parametrize("n_classes", [2, 3, 5, 9])
@pytest.mark.parametrize("prob", [0.1, 0.5, 0.85])
def test_fixed_rank_dependent_decrements_give_the_binomial_family(n_classes, prob):
    """Binomial(K-1, prob) is the special case with fixed, rank-dependent decrements."""
    torch.manual_seed(0)
    model = OrdinalModel(3, n_classes, hidden_dims=(), head="log_concave", dtype=torch.float64)
    n = n_classes - 1
    first = math.log(n) + math.log(prob / (1 - prob))
    decrements = [math.log((n - r + 1) * (r + 1) / (r * (n - r))) for r in range(1, n)]
    with torch.no_grad():
        model.head.transform.weight.zero_()
        model.head.transform.bias.copy_(
            torch.tensor([first, *_inverse_softplus(torch.tensor(decrements, dtype=torch.float64))])
        )
    X = torch.randn(5, 3, dtype=torch.float64)
    expected = _binomial_log_pmf(n, prob).expand(5, -1)
    torch.testing.assert_close(model(X), expected)


def test_the_family_is_closed_under_reversing_the_order():
    log_p = log_concave_log_probs(*_parameters(64, 7, scale=2.0, seed=5))
    reversed_log_p = log_p.flip(1)
    torch.testing.assert_close(
        log_concave_log_probs(*_parameters_for(reversed_log_p)), reversed_log_p
    )


def test_it_cannot_represent_a_polarized_outcome():
    """Mass at both ends and little in the middle violates log-concavity.

    The best log-concave approximation stays measurably far from the target,
    whereas an unrestricted softmax reproduces it exactly.
    """
    target = torch.tensor([0.45, 0.10, 0.45], dtype=torch.float64)
    entropy = -(target * target.log()).sum()
    first = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    raw = torch.zeros(1, 1, dtype=torch.float64, requires_grad=True)
    optimizer = torch.optim.Adam([first, raw], lr=0.05)
    for _ in range(1500):
        optimizer.zero_grad()
        cross_entropy = -(target * log_concave_log_probs(first, raw)[0]).sum()
        cross_entropy.backward()
        optimizer.step()
    assert cross_entropy.item() - entropy.item() > 0.1  # KL divergence from the target


@pytest.mark.parametrize("magnitude", [1e8, 1e30, 1e300])
def test_normalization_holds_for_extreme_parameters(magnitude):
    first = torch.tensor([1.0, -1.0], dtype=torch.float64) * magnitude
    raw = torch.tensor([[1.0, -1.0, 1.0], [-1.0, 1.0, 1.0]], dtype=torch.float64) * magnitude
    log_p = log_concave_log_probs(first, raw)
    torch.testing.assert_close(log_p.exp().sum(1), torch.ones(2, dtype=torch.float64))


def test_gradients_stay_finite_at_extreme_parameters():
    first, raw = _parameters(16, 5, scale=1e4)
    first.requires_grad_()
    raw.requires_grad_()
    log_p = log_concave_log_probs(first, raw)
    log_p[torch.arange(16), torch.arange(16) % 5].sum().backward()
    assert torch.isfinite(first.grad).all() and torch.isfinite(raw.grad).all()


def test_nonfinite_output_is_reported():
    first = torch.tensor([float("inf")], dtype=torch.float64)
    raw = torch.zeros(1, 1, dtype=torch.float64)
    with pytest.raises(FloatingPointError, match="Log-concave head"):
        log_concave_log_probs(first, raw)


def test_two_classes_reduce_to_ordinary_binary_probabilities():
    first, raw = _parameters(32, 2, scale=4.0)
    log_p = log_concave_log_probs(first, raw)
    expected = torch.stack([F.logsigmoid(-first), F.logsigmoid(first)], 1)
    torch.testing.assert_close(log_p, expected)


def test_the_head_has_no_cutpoints_or_shared_score():
    model = OrdinalModel(3, 4, (8,), head="log_concave")
    assert not hasattr(model, "cutpoints")
    with pytest.raises(AttributeError, match="no shared scalar score"):
        model.latent_score(torch.zeros(2, 3))


def test_checkpoint_round_trips_the_log_concave_head(tmp_path):
    torch.manual_seed(0)
    predictor = Predictor(OrdinalModel(3, 5, (8,), head="log_concave"), (1, 2, 3, 4, 5))
    X = torch.randn(10, 3, generator=torch.Generator().manual_seed(3)).numpy()
    save(predictor, tmp_path / "log_concave.pt")
    restored = load(tmp_path / "log_concave.pt")
    assert restored.model.head_name == "log_concave"
    torch.testing.assert_close(
        torch.from_numpy(restored.predict_log_proba(X)),
        torch.from_numpy(predictor.predict_log_proba(X)),
        rtol=0,
        atol=0,
    )


def test_log_concave_is_registered():
    assert "log_concave" in HEADS
