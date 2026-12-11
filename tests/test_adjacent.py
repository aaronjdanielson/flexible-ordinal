"""The adjacent-category head: validity, the defining log-odds identity, and ordering."""

import pytest
import torch
from torch.nn import functional as F

from flexible_ordinal import HEADS, OrdinalModel, Predictor, load, save
from flexible_ordinal.heads import adjacent_log_probs
from flexible_ordinal.train import _parameter_groups


def _logits(rows, n_classes, scale=1.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(rows, n_classes - 1, generator=g, dtype=torch.float64) * scale


def _model(n_classes=5, hidden_dims=(8,)):
    torch.manual_seed(0)
    return OrdinalModel(3, n_classes, hidden_dims, head="adjacent")


@pytest.mark.parametrize("n_classes", [2, 3, 5, 9])
@pytest.mark.parametrize("scale", [1.0, 20.0])
def test_arbitrary_logits_give_a_valid_distribution(n_classes, scale):
    log_p = adjacent_log_probs(_logits(128, n_classes, scale))
    assert log_p.shape == (128, n_classes)
    assert torch.isfinite(log_p).all() and (log_p <= 0).all()
    torch.testing.assert_close(log_p.exp().sum(1), torch.ones(128, dtype=torch.float64))


def test_logits_are_the_adjacent_category_log_odds():
    eta = _logits(64, 6, scale=3.0)
    log_p = adjacent_log_probs(eta)
    torch.testing.assert_close(log_p[:, 1:] - log_p[:, :-1], eta)


def test_one_shared_score_moves_every_adjacent_log_odds_equally():
    """Proportional adjacent odds: log odds minus intercepts is the same score."""
    model = _model()
    with torch.no_grad():
        model.head.intercepts.copy_(torch.tensor([0.7, -1.3, 2.0]))
    X = torch.randn(32, 3, generator=torch.Generator().manual_seed(2), dtype=torch.float64)
    log_p = model(X)
    beta = torch.cat([torch.zeros(1), model.head.intercepts.detach()]).double()
    shifted = (log_p[:, 1:] - log_p[:, :-1]) - beta
    score = model.latent_score(X).detach().double()
    torch.testing.assert_close(shifted, score[:, None].expand_as(shifted))


def test_a_larger_score_is_stochastically_larger():
    """The likelihood ratio p_k(s2) / p_k(s1) rises with k, so every CDF value falls."""
    beta = torch.tensor([0.0, 1.5, -0.5, 0.3], dtype=torch.float64)
    scores = torch.linspace(-4, 4, 41, dtype=torch.float64)
    log_p = adjacent_log_probs(beta[None, :] + scores[:, None])
    cdf = log_p.exp().cumsum(dim=1)[:, :-1]
    assert (cdf.diff(dim=0) < 0).all()
    ratio = (log_p[1:] - log_p[:-1]).diff(dim=1)
    assert (ratio > 0).all()


def test_the_first_intercept_is_anchored():
    """A constant added to the score and every intercept is not identified."""
    model = _model(n_classes=5)
    assert model.head.intercepts.shape == (3,)


@pytest.mark.parametrize("magnitude", [1e8, 1e30, 1e300])
def test_normalization_holds_for_extreme_logits(magnitude):
    eta = torch.tensor([[1.0, -1.0, 1.0, -1.0], [-1.0, -1.0, 1.0, 1.0]], dtype=torch.float64)
    log_p = adjacent_log_probs(eta * magnitude)
    torch.testing.assert_close(log_p.exp().sum(1), torch.ones(2, dtype=torch.float64))


def test_gradients_stay_finite_at_extreme_logits():
    eta = (_logits(16, 5) * 1e4).requires_grad_()
    log_p = adjacent_log_probs(eta)
    log_p[torch.arange(16), torch.arange(16) % 5].sum().backward()
    assert torch.isfinite(eta.grad).all()


def test_nonfinite_output_is_reported():
    eta = torch.tensor([[float("inf"), 0.0]], dtype=torch.float64)
    with pytest.raises(FloatingPointError, match="Adjacent-category head"):
        adjacent_log_probs(eta)


def test_two_classes_reduce_to_ordinary_binary_probabilities():
    eta = _logits(32, 2, scale=4.0)
    log_p = adjacent_log_probs(eta)
    expected = torch.cat([F.logsigmoid(-eta), F.logsigmoid(eta)], 1)
    torch.testing.assert_close(log_p, expected)


def test_the_intercepts_are_not_weight_decayed():
    model = _model()
    decayed, undecayed = _parameter_groups(model, weight_decay=1e-3)
    assert [id(p) for p in undecayed["params"]] == [id(model.head.intercepts)]
    assert id(model.head.score.weight) in {id(p) for p in decayed["params"]}


def test_it_has_a_shared_score_but_no_cutpoints():
    model = _model()
    assert model.latent_score(torch.zeros(2, 3)).shape == (2,)
    assert not hasattr(model, "cutpoints")


def test_checkpoint_round_trips_the_adjacent_head(tmp_path):
    model = _model()
    with torch.no_grad():
        model.head.intercepts.copy_(torch.tensor([0.4, -0.2, 1.1]))
    predictor = Predictor(model, ("a", "b", "c", "d", "e"))
    X = torch.randn(10, 3, generator=torch.Generator().manual_seed(3)).numpy()
    save(predictor, tmp_path / "adjacent.pt")
    restored = load(tmp_path / "adjacent.pt")
    assert restored.model.head_name == "adjacent"
    torch.testing.assert_close(
        torch.from_numpy(restored.predict_log_proba(X)),
        torch.from_numpy(predictor.predict_log_proba(X)),
        rtol=0,
        atol=0,
    )


def test_adjacent_is_registered():
    assert "adjacent" in HEADS
