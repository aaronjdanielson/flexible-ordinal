import numpy as np
import pytest
import torch
from torch.nn import functional as F

from flexible_ordinal import OrdinalModel, Predictor, evaluate
from flexible_ordinal.model import cutpoints, ordered_log_probs


@pytest.mark.parametrize("n_classes", [2, 3, 7])
def test_log_likelihood_matches_cdf_differences(n_classes):
    score = torch.linspace(-3, 3, 11, dtype=torch.float64)
    raw = torch.linspace(-1, 2, n_classes - 2, dtype=torch.float64)
    cdf = torch.sigmoid(cutpoints(raw)[None, :] - score[:, None])
    endpoints = torch.cat([torch.zeros(11, 1), cdf, torch.ones(11, 1)], dim=1)
    expected = endpoints.diff(dim=1)
    actual = ordered_log_probs(score, raw).exp()
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(actual.sum(1), torch.ones_like(score))
    assert cutpoints(raw)[0] == 0
    assert (cutpoints(raw).diff() > 0).all()


def test_binary_case_matches_binary_logistic_likelihood():
    score = torch.tensor([-1000.0, -2.0, 0.0, 2.0, 1000.0], dtype=torch.float64)
    target = torch.tensor([1, 0, 1, 1, 0])
    ordinal = F.nll_loss(ordered_log_probs(score, score.new_empty(0)), target)
    binary = F.binary_cross_entropy_with_logits(score, target.double())
    torch.testing.assert_close(ordinal, binary)


def test_extreme_scores_and_tiny_gaps_have_finite_loss_and_gradients():
    score = torch.tensor([-10000.0, 0.0, 10000.0], requires_grad=True)
    raw = torch.tensor([-100.0, -20.0, 3.0, 40.0], requires_grad=True)
    log_p = ordered_log_probs(score, raw)
    assert torch.isfinite(log_p).all()
    torch.testing.assert_close(log_p.logsumexp(1), torch.zeros(3), atol=1e-5, rtol=0)
    (-log_p.mean()).backward()
    assert torch.isfinite(score.grad).all()
    assert torch.isfinite(raw.grad).all()


def test_autograd_matches_finite_differences():
    score = torch.tensor([-1.0, 0.5, 2.0], dtype=torch.float64, requires_grad=True)
    raw = torch.tensor([-3.0, 1.0], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(ordered_log_probs, (score, raw))


def test_increasing_score_moves_cdf_down_at_every_threshold():
    score = torch.tensor([-2.0, 0.0, 2.0])
    raw = torch.tensor([0.0, 1.0])
    cdf = ordered_log_probs(score, raw).exp().cumsum(1)[:, :-1]
    assert (cdf[1:] < cdf[:-1]).all()


def test_prediction_rules_sampling_and_original_labels():
    model = OrdinalModel(1, 3, hidden_dims=())
    with torch.no_grad():
        model.head.score.weight.zero_()
        model.head.score.bias.fill_(0.3)
    predictor = Predictor(model, ("low", "middle", "high"))
    X = np.zeros((1, 1))
    p = predictor.predict_proba(X)[0]
    cdf = predictor.predict_cdf(X)[0]
    assert predictor.predict(X)[0] == predictor.classes[p.argmax()]
    assert predictor.predict(X, rule="median")[0] == predictor.classes[(cdf < 0.5).sum()]
    draws = predictor.sample(X, n_draws=20000, seed=4)
    np.testing.assert_array_equal(draws, predictor.sample(X, n_draws=20000, seed=4))
    observed = np.array([(draws == name).mean() for name in predictor.classes])
    np.testing.assert_allclose(observed, p, atol=0.015)


def test_metrics_against_hand_calculation():
    class FixedPredictor:
        classes = ("low", "middle", "high")

        def predict_log_proba(self, X):
            return np.log([[0.5, 0.25, 0.25], [0.1, 0.2, 0.7]])

    metrics = evaluate(FixedPredictor(), None, ["middle", "high"])
    assert metrics["nll"] == pytest.approx((-np.log(0.25) - np.log(0.7)) / 2)
    assert metrics["rps"] == pytest.approx(0.103125)
    assert metrics["accuracy"] == 0.5
    assert metrics["rank_mae"] == 0.5


def test_evaluation_uses_log_probabilities_even_when_probabilities_underflow():
    model = OrdinalModel(1, 2, hidden_dims=())
    with torch.no_grad():
        model.head.score.weight.zero_()
        model.head.score.bias.fill_(1000.0)
    predictor = Predictor(model, (1, 2))
    assert predictor.predict_proba([[0.0]])[0, 0] == 0
    assert evaluate(predictor, [[0.0]], [1])["nll"] == pytest.approx(1000.0)
