"""The CORN-style continuation head: validity, the loss identity, expressiveness."""

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from flexible_ordinal import HEADS, OrdinalModel, Predictor, fit, load, save
from flexible_ordinal.heads import continuation_log_probs
from flexible_ordinal.losses import nll


def _logits(rows, n_classes, scale=1.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(rows, n_classes - 1, generator=g, dtype=torch.float64) * scale


@pytest.mark.parametrize("n_classes", [2, 3, 5, 9])
@pytest.mark.parametrize("scale", [1.0, 20.0])
def test_arbitrary_logits_give_a_valid_distribution(n_classes, scale):
    """No ordering constraint is needed: the chain-rule products telescope."""
    log_p = continuation_log_probs(_logits(128, n_classes, scale))
    assert log_p.shape == (128, n_classes)
    assert torch.isfinite(log_p).all() and (log_p <= 0).all()
    torch.testing.assert_close(log_p.exp().sum(1),
                               torch.ones(128, dtype=torch.float64))


def test_it_cannot_produce_negative_mass_where_differencing_would():
    """Frank-Hall differencing of independent thresholds can cross; this cannot.

    The same logits read as unconditional survival probabilities give a rising
    curve and therefore negative differenced mass; read as conditional
    continuations they remain a valid distribution.
    """
    z = torch.tensor([[-2.0, 3.0, -1.0]], dtype=torch.float64)   # deliberately "crossing"
    survival = torch.sigmoid(z)
    padded = torch.cat([torch.ones(1, 1, dtype=torch.float64), survival,
                        torch.zeros(1, 1, dtype=torch.float64)], dim=1)
    differenced = -padded.diff(dim=1)
    assert (differenced < 0).any(), "this logit vector should cross"
    assert (continuation_log_probs(z).exp() >= 0).all()
    torch.testing.assert_close(continuation_log_probs(z).exp().sum(),
                               torch.tensor(1.0, dtype=torch.float64))


def test_it_reconstructs_an_arbitrary_strictly_positive_distribution():
    """Expressiveness: with unrestricted logits every positive vector is reachable."""
    rng = np.random.default_rng(0)
    target = rng.dirichlet([1.5] * 6, size=50)
    p = torch.tensor(target, dtype=torch.float64)
    survival = p.flip(1).cumsum(1).flip(1)[:, 1:]          # q_k = P(Y > k)
    preceding = torch.cat([torch.ones(len(p), 1, dtype=torch.float64),
                           survival[:, :-1]], dim=1)      # q_{k-1}
    z = torch.logit(survival / preceding)                  # r_k = q_k / q_{k-1}
    torch.testing.assert_close(continuation_log_probs(z).exp(), p)


def test_categorical_nll_equals_the_corn_conditional_subset_loss():
    """The common loss reproduces CORN exactly, before CORN's own normalization.

    For Y = m the indicator 1{Y >= k} selects k = 1..m, contributing
    -sum_{j<m} log r_j - log(1 - r_m), which is -log p_m term by term.
    """
    n_classes = 5
    z = _logits(64, n_classes, scale=2.0, seed=3)
    g = torch.Generator().manual_seed(4)
    ranks = torch.randint(0, n_classes, (64,), generator=g)

    categorical = nll(continuation_log_probs(z), ranks) * len(ranks)

    corn = torch.zeros((), dtype=torch.float64)
    for i in range(len(ranks)):
        for k in range(n_classes - 1):
            if ranks[i] >= k:                              # conditional subset
                target = 1.0 if ranks[i] > k else 0.0
                corn = corn - (target * F.logsigmoid(z[i, k])
                               + (1 - target) * F.logsigmoid(-z[i, k]))
    torch.testing.assert_close(categorical, corn)


def test_the_conditional_mask_is_not_all_rows_at_every_threshold():
    """Using all rows at each threshold is CORAL, not CORN, and differs."""
    n_classes = 4
    z = _logits(40, n_classes, scale=1.5, seed=5)
    ranks = torch.randint(0, n_classes, (40,), generator=torch.Generator().manual_seed(6))
    unconditional = torch.zeros((), dtype=torch.float64)
    for i in range(len(ranks)):
        for k in range(n_classes - 1):
            target = 1.0 if ranks[i] > k else 0.0
            unconditional = unconditional - (target * F.logsigmoid(z[i, k])
                                             + (1 - target) * F.logsigmoid(-z[i, k]))
    categorical = nll(continuation_log_probs(z), ranks) * len(ranks)
    assert not torch.isclose(categorical, unconditional)


def test_gradients_stay_finite_at_extreme_logits():
    z = _logits(16, 6, scale=50.0, seed=7).requires_grad_(True)
    ranks = torch.randint(0, 6, (16,), generator=torch.Generator().manual_seed(8))
    loss = nll(continuation_log_probs(z), ranks)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(z.grad).all()


def test_two_classes_reduce_to_ordinary_binary_probabilities():
    z = _logits(32, 2, scale=3.0, seed=9)
    expected = torch.cat([torch.sigmoid(-z), torch.sigmoid(z)], dim=1)
    torch.testing.assert_close(continuation_log_probs(z).exp(), expected)


def test_the_head_has_no_cutpoints_or_shared_score():
    """It drops the shared-score restriction, so those properties must not exist."""
    model = OrdinalModel(3, 5, hidden_dims=(4,), head="continuation")
    assert not hasattr(model, "cutpoints")
    with pytest.raises(AttributeError, match="no shared scalar score"):
        model.latent_score(torch.zeros(2, 3))


@pytest.mark.parametrize("loss_name", ["nll", "cumulative_bce", "rps"])
def test_fit_trains_the_continuation_head_with_every_loss(loss_name):
    rng = np.random.default_rng(11)
    X = rng.normal(size=(150, 3))
    y = np.asarray(["a", "b", "c", "d"])[rng.integers(0, 4, 150)]
    result = fit(X[:100], y[:100], X[100:], y[100:], classes=["a", "b", "c", "d"],
                 head="continuation", loss=loss_name, hidden_dims=(6,),
                 epochs=4, patience=4, seed=0)
    assert result.head == "continuation"
    p = result.predictor.predict_proba(X)
    assert np.isfinite(p).all() and (p >= 0).all()
    np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-6)


def test_checkpoint_round_trips_the_continuation_head(tmp_path):
    torch.manual_seed(0)
    predictor = Predictor(OrdinalModel(3, 5, hidden_dims=(4,), head="continuation"),
                          (1, 2, 3, 4, 5))
    X = np.random.default_rng(12).normal(size=(8, 3))
    expected = predictor.predict_log_proba(X)
    save(predictor, tmp_path / "c.pt")
    restored = load(tmp_path / "c.pt")
    assert restored.model.head_name == "continuation"
    np.testing.assert_array_equal(restored.predict_log_proba(X), expected)


def test_continuation_is_registered():
    assert "continuation" in HEADS


def test_large_negative_float32_logits_do_not_overflow_the_path():
    """Several finite float32 log probabilities can overflow when summed.

    logsigmoid(-3e38) is -3e38, and two of those exceed the float32 range, so
    accumulating in the input dtype produced -inf log probabilities. Accumulation
    is in float64.
    """
    z = torch.tensor([[-3e38, -3e38, 0.0]], dtype=torch.float32)
    log_p = continuation_log_probs(z)
    assert log_p.dtype == torch.float64
    assert torch.isfinite(log_p).all()
    torch.testing.assert_close(log_p.exp().sum(1), torch.ones(1, dtype=torch.float64))


def test_nonfinite_continuation_output_is_reported():
    with pytest.raises(FloatingPointError):
        continuation_log_probs(torch.tensor([[float("nan"), 0.0]], dtype=torch.float64))
