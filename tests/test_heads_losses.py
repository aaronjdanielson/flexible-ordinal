"""Phase A acceptance checks: head contract, loss identities, and tail stability."""

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from flexible_ordinal import HEADS, LOSSES, OrdinalModel, Predictor, fit, load, save
from flexible_ordinal.losses import cumulative_bce, log_cdf_and_survival, nll, rps


def _model(head, n_features=3, n_classes=4, hidden_dims=(8,)):
    torch.manual_seed(0)
    return OrdinalModel(n_features, n_classes, hidden_dims, head=head)


@pytest.mark.parametrize("head", sorted(HEADS))
def test_every_head_returns_normalized_log_probabilities(head):
    model = _model(head)
    X = torch.randn(16, 3, generator=torch.Generator().manual_seed(1))
    log_p = model(X)
    assert log_p.shape == (16, 4)
    assert torch.isfinite(log_p).all()
    assert (log_p <= 0).all()
    # The continuation and cumulative heads accumulate and return float64.
    torch.testing.assert_close(log_p.exp().sum(1), torch.ones(16, dtype=log_p.dtype))


def test_softmax_nll_agrees_with_cross_entropy():
    model = _model("softmax")
    X = torch.randn(32, 3, generator=torch.Generator().manual_seed(2))
    y = torch.randint(0, 4, (32,), generator=torch.Generator().manual_seed(3))
    logits = model.head.logits(model.shared_features(X))
    torch.testing.assert_close(nll(model(X), y), F.cross_entropy(logits, y))


def test_cumulative_bce_on_shared_score_is_the_coral_objective():
    """With the PO head, cumulative BCE is CORAL under the identification b_k = -alpha_k."""
    model = _model("proportional_odds")
    X = torch.randn(32, 3, generator=torch.Generator().manual_seed(4))
    y = torch.randint(0, 4, (32,), generator=torch.Generator().manual_seed(5))
    log_p = model(X)

    score = model.latent_score(X)
    alpha = model.cutpoints
    # CORAL scores P(Y > k) = sigmoid(f - alpha_k); targets below are 1{Y <= k}.
    direct_logits = alpha[None, :] - score[:, None]
    targets = (y[:, None] <= torch.arange(3)[None, :]).float()
    direct = F.binary_cross_entropy_with_logits(direct_logits, targets)
    torch.testing.assert_close(cumulative_bce(log_p, y), direct)


def test_rps_matches_a_hand_calculation():
    # p = (0.2, 0.3, 0.5), observed class 2 (rank 1). CDF = (0.2, 0.5).
    # targets 1{Y<=k} = (0, 1). squared errors = (0.04, 0.25); mean = 0.145.
    log_p = torch.log(torch.tensor([[0.2, 0.3, 0.5]], dtype=torch.float64))
    y = torch.tensor([1])
    assert float(rps(log_p, y)) == pytest.approx(0.145)


def test_log_cdf_and_survival_are_complementary():
    log_p = F.log_softmax(torch.randn(8, 5, generator=torch.Generator().manual_seed(6)), 1)
    log_cdf, log_survival = log_cdf_and_survival(log_p)
    total = torch.stack([log_cdf, log_survival], -1).logsumexp(-1)
    torch.testing.assert_close(total, torch.zeros_like(total), atol=1e-6, rtol=0)


@pytest.mark.parametrize("loss_name", sorted(LOSSES))
def test_extreme_scores_keep_losses_and_gradients_finite(loss_name):
    """No probability clipping: tail boundaries must stay usable in log space."""
    model = _model("proportional_odds", n_features=1, n_classes=3, hidden_dims=())
    with torch.no_grad():
        model.head.score.weight.zero_()
        model.head.score.bias.fill_(-800.0)  # underflows in probability space
    X = torch.zeros(4, 1)
    y = torch.tensor([2, 2, 0, 1])
    assert (model(X).exp() == 0).any()  # genuinely underflowed
    loss = LOSSES[loss_name](model(X), y)
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)


def test_two_classes_collapse_nll_and_cumulative_bce_but_not_rps():
    """K=2 is a sanity case: one boundary makes NLL and cumulative BCE coincide."""
    log_p = F.log_softmax(torch.randn(64, 2, generator=torch.Generator().manual_seed(7)), 1)
    y = torch.randint(0, 2, (64,), generator=torch.Generator().manual_seed(8))
    torch.testing.assert_close(nll(log_p, y), cumulative_bce(log_p, y))
    # RPS becomes the binary Brier score, which is a different objective.
    brier = (log_p.exp()[:, 0] - (y == 0).float()).square().mean()
    torch.testing.assert_close(rps(log_p, y), brier)
    assert not torch.isclose(rps(log_p, y), nll(log_p, y))


@pytest.mark.parametrize("head", sorted(HEADS))
@pytest.mark.parametrize("loss_name", sorted(LOSSES))
def test_fit_accepts_every_head_and_loss_and_logs_both(head, loss_name):
    rng = np.random.default_rng(11)
    X = rng.normal(size=(120, 3))
    y = np.asarray(["a", "b", "c"])[rng.integers(0, 3, 120)]
    result = fit(
        X[:80],
        y[:80],
        X[80:],
        y[80:],
        classes=["a", "b", "c"],
        head=head,
        loss=loss_name,
        hidden_dims=(4,),
        epochs=3,
        patience=3,
        seed=0,
    )
    assert result.head == head and result.loss == loss_name
    assert set(result.history[0]) == {
        "epoch",
        "train_objective",
        "train_nll",
        "valid_nll",
        "valid_rps",
    }
    p = result.predictor.predict_proba(X)
    assert np.isfinite(p).all() and (p >= 0).all()
    np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-5)


def test_heads_without_a_shared_score_reject_those_properties():
    model = _model("softmax")
    with pytest.raises(AttributeError, match="no shared scalar score"):
        model.latent_score(torch.zeros(2, 3))
    with pytest.raises(AttributeError, match="no global cutpoints"):
        _ = model.cutpoints


def test_format_two_checkpoint_round_trips_a_non_default_head(tmp_path):
    model = _model("softmax")
    predictor = Predictor(model, ("a", "b", "c", "d"))
    X = np.random.default_rng(12).normal(size=(10, 3))
    expected = predictor.predict_log_proba(X)
    path = tmp_path / "softmax.pt"
    save(predictor, path)
    restored = load(path)
    assert restored.model.head_name == "softmax"
    np.testing.assert_array_equal(restored.predict_log_proba(X), expected)


def test_version_one_checkpoint_migrates_and_reproduces_saved_predictions():
    """A real v0.1.0 artifact, not a synthetic one with the version key rewritten."""
    root = __import__("pathlib").Path(__file__).parent / "data"
    reference = np.load(root / "v1_reference.npz", allow_pickle=True)
    predictor = load(root / "v1_checkpoint.pt")
    assert predictor.model.head_name == "proportional_odds"
    assert predictor.classes == tuple(reference["classes"])
    # Not bit-exact: the reference was produced when standardization ran in
    # float32. Centering now happens in float64, which shifts results by a few
    # float32 ulps. The migration itself is exact; this tolerance is round-off.
    np.testing.assert_allclose(
        predictor.predict_log_proba(reference["X"]),
        reference["log_proba"],
        rtol=0,
        atol=1e-5,
    )


def test_unknown_head_and_loss_names_are_rejected():
    with pytest.raises(ValueError, match="Unknown head"):
        OrdinalModel(2, 3, head="coral")
    with pytest.raises(ValueError, match="Unknown loss"):
        fit([[0.0]], ["a"], [[0.0]], ["a"], classes=["a", "b"], loss="emd")


def test_losses_stay_finite_at_exact_zero_masses():
    """Selecting the observed side avoids 0 * log(0) for custom log probabilities."""
    inf = float("inf")
    log_p = torch.tensor([[0.0, -inf, -inf], [-inf, -inf, 0.0], [-inf, 0.0, -inf]])
    ranks = torch.tensor([0, 2, 1])
    for name, loss in LOSSES.items():
        assert float(loss(log_p, ranks)) == 0.0, name


def test_rps_keeps_a_small_survival_probability():
    """(C - 1)^2 is computed as S^2, which survives when C rounds to one in float32."""
    log_p = torch.tensor([[0.0, -30.0]])  # P(Y > first) = exp(-30)
    assert float(rps(log_p, torch.tensor([0]))) == pytest.approx(np.exp(-60.0), rel=1e-4)
