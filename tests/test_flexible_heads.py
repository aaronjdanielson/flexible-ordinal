"""Independent probability identities and integration checks for the new heads."""

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from flexible_ordinal import OrdinalModel, Predictor, evaluate, fit, load, save
from flexible_ordinal.heads import (
    continuation_log_probs,
    ordered_log_probs,
    transformation_log_probs,
)


@pytest.fixture(scope="module", autouse=True)
def one_thread():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.mark.parametrize("n_classes", [2, 3, 8])
def test_both_parameterizations_recover_arbitrary_distributions(n_classes):
    rng = np.random.default_rng(105)
    p = torch.tensor(rng.dirichlet(np.ones(n_classes), 20), dtype=torch.float64)
    cdf = p.cumsum(1)[:, :-1]
    survival = p.flip(1).cumsum(1).flip(1)
    r = survival[:, 1:] / survival[:, :-1]
    log_p = continuation_log_probs(torch.logit(r))
    torch.testing.assert_close(log_p.exp(), p, rtol=1e-12, atol=1e-14)

    h = torch.logit(cdf)
    gaps = h.diff(dim=1)
    raw_gaps = gaps + torch.log(-torch.expm1(-gaps))  # inverse softplus
    log_p = transformation_log_probs(h[:, 0], raw_gaps)
    torch.testing.assert_close(log_p.exp(), p, rtol=1e-12, atol=1e-14)


def test_corn_nll_and_gradients_equal_conditional_subset_likelihood():
    z = torch.linspace(-2.0, 3.0, 20, dtype=torch.float64).reshape(5, 4).requires_grad_()
    ranks = torch.arange(5)
    boundaries = torch.arange(4)
    eligible = ranks[:, None] >= boundaries
    target = (ranks[:, None] > boundaries).double()
    terms = F.binary_cross_entropy_with_logits(z, target, reduction="none")
    numerator = terms[eligible].sum()
    direct = numerator / len(ranks)
    actual = F.nll_loss(continuation_log_probs(z), ranks)
    torch.testing.assert_close(actual, direct, rtol=1e-12, atol=1e-12)
    gradient = torch.autograd.grad(actual, z, retain_graph=True)[0]
    reference = torch.autograd.grad(direct, z)[0]
    torch.testing.assert_close(gradient, reference, rtol=1e-12, atol=1e-12)
    assert (gradient[~eligible] == 0).all()
    # Original CORN divides the same numerator by eligible tasks, not by rows.
    original = numerator / eligible.sum()
    torch.testing.assert_close(original, actual * len(ranks) / eligible.sum())


def test_cumulative_gradients_match_direct_cdf_differences():
    first = torch.tensor([-1.0, 0.3, 1.0], dtype=torch.float64, requires_grad=True)
    gaps = torch.tensor(
        [[0.2, -0.8], [-1.0, 0.5], [0.7, 1.0]], dtype=torch.float64, requires_grad=True
    )
    h = torch.cat([first[:, None], first[:, None] + F.softplus(gaps).cumsum(1)], 1)
    padded = torch.cat([h.new_zeros(3, 1), h.sigmoid(), h.new_ones(3, 1)], 1)
    direct = padded.diff(dim=1).log()
    actual = transformation_log_probs(first, gaps)
    torch.testing.assert_close(actual, direct, rtol=1e-12, atol=1e-12)
    ranks = torch.tensor([0, 1, 3])
    g_actual = torch.autograd.grad(F.nll_loss(actual, ranks), (first, gaps), retain_graph=True)
    g_direct = torch.autograd.grad(F.nll_loss(direct, ranks), (first, gaps))
    for a, b in zip(g_actual, g_direct, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)
    assert torch.autograd.gradcheck(transformation_log_probs, (first, gaps))


@pytest.mark.parametrize("n_classes", [2, 6])
def test_cumulative_contains_proportional_odds(n_classes):
    score = torch.linspace(-4.0, 4.0, 11, dtype=torch.float64)
    gaps = torch.linspace(-1.0, 1.0, n_classes - 2, dtype=torch.float64)
    reference = ordered_log_probs(score, gaps)
    actual = transformation_log_probs(-score, gaps.expand(len(score), -1))
    torch.testing.assert_close(actual, reference, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("head", ["continuation", "cumulative"])
def test_binary_case_is_logistic_with_the_correct_orientation(head):
    z = torch.tensor([-2.0, 0.0, 3.0], dtype=torch.float64)
    if head == "continuation":
        actual = continuation_log_probs(z[:, None]).exp()
        expected = torch.stack([(-z).sigmoid(), z.sigmoid()], 1)
    else:
        actual = transformation_log_probs(z, z.new_empty(3, 0)).exp()
        expected = torch.stack([z.sigmoid(), (-z).sigmoid()], 1)
    torch.testing.assert_close(actual, expected)


def test_cumulative_preserves_small_gap_after_large_offset_cancels():
    first = torch.tensor([-1e20], dtype=torch.float64, requires_grad=True)
    gaps = torch.tensor([[1e20, 0.0]], dtype=torch.float64, requires_grad=True)
    log_p = transformation_log_probs(first, gaps)
    expected = torch.tensor([[0.0, 0.5, 1 / 6, 1 / 3]], dtype=torch.float64)
    assert torch.isfinite(log_p).all()
    torch.testing.assert_close(log_p.exp(), expected, rtol=1e-12, atol=1e-14)
    gradients = torch.autograd.grad(-log_p[0, 2], (first, gaps))
    assert all(torch.isfinite(g).all() for g in gradients)


def test_continuation_accumulates_finite_float32_logits_in_float64():
    z = torch.tensor([[-3e38, -3e38, 0.0]], dtype=torch.float32, requires_grad=True)
    log_p = continuation_log_probs(z)
    assert log_p.dtype == torch.float64 and torch.isfinite(log_p).all()
    torch.testing.assert_close(log_p.logsumexp(1), torch.zeros(1, dtype=torch.float64))
    assert torch.isfinite(torch.autograd.grad(-log_p[0, -1], z)[0]).all()


@pytest.mark.parametrize("head", ["continuation", "cumulative"])
@pytest.mark.parametrize("loss", ["nll", "cumulative_bce", "rps"])
def test_extreme_logit_losses_have_finite_gradients(head, loss):
    from flexible_ordinal.losses import make_loss

    z = torch.tensor(
        [[-100.0, -120.0, 80.0], [90.0, 120.0, -100.0]], dtype=torch.float64, requires_grad=True
    )
    log_p = (
        continuation_log_probs(z)
        if head == "continuation"
        else transformation_log_probs(z[:, 0], z[:, 1:])
    )
    ranks = torch.tensor([2, 1])
    value = make_loss(loss)(log_p, ranks)
    assert torch.isfinite(value)
    assert torch.isfinite(torch.autograd.grad(value, z)[0]).all()


@pytest.mark.parametrize("head", ["continuation", "cumulative"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_checkpoint_round_trip_and_new_data_prediction(head, dtype, tmp_path):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(41)
        model = OrdinalModel(2, 4, hidden_dims=(5,), head=head, dtype=dtype)
    model.feature_mean.copy_(torch.tensor([1.7e9, 0.0], dtype=torch.float64))
    predictor = Predictor(model, ("low", "medium", "high", "very high"))
    X = np.array([[1.7e9 + 1, -1.0], [1.7e9 + 2, 1.0], [1.7e9 + 3, 0.0]])
    expected = predictor.predict_log_proba(X)
    path = tmp_path / "model.pt"
    save(predictor, path)
    restored = load(path)
    assert restored.model.parameter_dtype == dtype
    assert restored.classes == predictor.classes
    np.testing.assert_array_equal(restored.predict_log_proba(X), expected)
    assert restored.predict_log_proba(X[:1]).shape == (1, 4)


@pytest.mark.parametrize("head", ["continuation", "cumulative"])
@pytest.mark.parametrize("loss", ["nll", "cumulative_bce", "rps"])
def test_training_and_best_validation_checkpoint(head, loss):
    rng = np.random.default_rng(26)
    ranks = np.tile(np.arange(4), 30)
    X = np.column_stack([ranks + rng.normal(0, 0.3, len(ranks)), rng.normal(size=len(ranks))])
    train = np.arange(80)
    valid = np.arange(80, 120)
    classes = (10, 20, 40, 90)
    labels = np.asarray(classes)[ranks]
    result = fit(
        X[train],
        labels[train],
        X[valid],
        labels[valid],
        classes=classes,
        head=head,
        loss=loss,
        hidden_dims=(6,),
        epochs=8,
        patience=8,
        batch_size=24,
        learning_rate=0.03,
        seed=8,
    )
    scores = evaluate(result.predictor, X[valid], labels[valid])
    assert np.isfinite(list(scores.values())).all()
    assert scores["nll"] == pytest.approx(min(row["valid_nll"] for row in result.history), rel=1e-6)
    assert result.head == head and result.loss == loss
