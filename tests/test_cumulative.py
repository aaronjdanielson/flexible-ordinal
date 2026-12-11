"""The ONTRAM-style flexible cumulative head with input-dependent gaps."""

import numpy as np
import pytest
import torch

from flexible_ordinal import HEADS, OrdinalModel, Predictor, fit, load, save
from flexible_ordinal.heads import (
    cutpoints,
    ordered_log_probs,
    transformation_log_probs,
)


def _params(rows, n_classes, scale=1.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (
        torch.randn(rows, generator=g, dtype=torch.float64) * scale,
        torch.randn(rows, n_classes - 2, generator=g, dtype=torch.float64) * scale,
    )


@pytest.mark.parametrize("n_classes", [2, 3, 5, 9])
@pytest.mark.parametrize("scale", [1.0, 15.0])
def test_arbitrary_parameters_give_a_valid_distribution(n_classes, scale):
    log_p = transformation_log_probs(*_params(64, n_classes, scale))
    assert log_p.shape == (64, n_classes)
    assert torch.isfinite(log_p).all() and (log_p <= 0).all()
    torch.testing.assert_close(log_p.exp().sum(1), torch.ones(64, dtype=torch.float64))


@pytest.mark.parametrize("scale", [1.0, 15.0])
def test_thresholds_never_cross(scale):
    """Ordering holds by construction, so the cumulative curve can never decrease.

    Only non-decreasing is asserted at large scale: a gap can be small enough that
    h + softplus(gap) rounds back to h, tying two reported thresholds. That is a
    representational limit of the printed values, not a loss of validity -- the
    likelihood takes its gap from logsigmoid(gap) directly, so the distribution
    stays correct (see the normalization test).
    """
    first, gaps = _params(200, 7, scale, seed=1)
    h = torch.cat(
        [first[:, None], first[:, None] + torch.nn.functional.softplus(gaps).cumsum(1)], 1
    )
    assert (h.diff(dim=1) >= 0).all()
    assert (torch.sigmoid(h).diff(dim=1) >= 0).all()


def test_thresholds_are_strictly_ordered_at_realistic_scale():
    first, gaps = _params(200, 7, scale=1.0, seed=1)
    h = torch.cat(
        [first[:, None], first[:, None] + torch.nn.functional.softplus(gaps).cumsum(1)], 1
    )
    assert (h.diff(dim=1) > 0).all()


def test_it_nests_the_proportional_odds_distribution():
    """Constant gaps and first = -f(x) reproduce the reference distribution.

    This is mathematical nesting, not bitwise equality: the two helpers
    accumulate in different orders, so they agree to floating-point tolerance
    (about 4e-15 across random cases) rather than exactly.
    """
    score = torch.linspace(-3, 3, 11, dtype=torch.float64)
    raw = torch.tensor([-0.5, 0.8, 1.2], dtype=torch.float64)
    reference = ordered_log_probs(score, raw)
    flexible = transformation_log_probs(cutpoints(raw)[0] - score, raw.expand(11, -1))
    torch.testing.assert_close(flexible, reference)


def test_input_dependent_gaps_break_proportional_odds():
    """Logit-CDF differences must vary across rows once the gaps depend on x."""
    first = torch.zeros(2, dtype=torch.float64)
    gaps = torch.tensor([[0.1, 0.1], [3.0, 3.0]], dtype=torch.float64)
    p = transformation_log_probs(first, gaps).exp()
    cdf = p.cumsum(1)[:, :-1]
    spacing = torch.logit(cdf).diff(dim=1)
    assert not torch.allclose(spacing[0], spacing[1]), "gaps should differ by row"


def test_the_first_threshold_is_free_not_anchored():
    """Anchoring h(1, x) at zero would force C_1 = 1/2 for every row."""
    gaps = torch.zeros(3, 2, dtype=torch.float64)
    first = torch.tensor([-2.0, 0.0, 2.0], dtype=torch.float64)
    cdf1 = transformation_log_probs(first, gaps).exp()[:, 0]
    assert not torch.allclose(cdf1, torch.full((3,), 0.5, dtype=torch.float64))
    torch.testing.assert_close(cdf1, torch.sigmoid(first))


def test_it_reconstructs_an_arbitrary_strictly_positive_distribution():
    rng = np.random.default_rng(0)
    target = torch.tensor(rng.dirichlet([1.5] * 5, size=40), dtype=torch.float64)
    cdf = target.cumsum(1)[:, :-1]
    h = torch.logit(cdf)
    first = h[:, 0]
    gaps = torch.log(torch.expm1(h.diff(dim=1)))  # inverse softplus
    torch.testing.assert_close(transformation_log_probs(first, gaps).exp(), target)


def test_two_classes_reduce_to_ordinary_binary_probabilities():
    first = torch.tensor([-1.0, 0.5], dtype=torch.float64)
    gaps = torch.zeros(2, 0, dtype=torch.float64)
    expected = torch.stack([torch.sigmoid(first), torch.sigmoid(-first)], dim=1)
    torch.testing.assert_close(transformation_log_probs(first, gaps).exp(), expected)


def test_gradients_stay_finite_at_extreme_parameters():
    first, gaps = _params(16, 6, scale=40.0, seed=2)
    first, gaps = first.requires_grad_(True), gaps.requires_grad_(True)
    ranks = torch.randint(0, 6, (16,), generator=torch.Generator().manual_seed(3))
    loss = torch.nn.functional.nll_loss(transformation_log_probs(first, gaps), ranks)
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(first.grad).all() and torch.isfinite(gaps.grad).all()


def test_a_cancelling_first_threshold_and_gap_keeps_the_later_gap():
    """The recurrence must be applied one gap at a time, not as first + cumsum.

    With first = -1e20 and gaps [1e20, 0] the large gap cancels the large negative
    first threshold, landing the second and third thresholds near zero where the
    sigmoid is not saturated. Accumulating the gaps first rounds the small final
    gap away (1e20 + 0.693 == 1e20 in float64) and the identity then reports
    probabilities summing to 1.125. Adding each gap to the already-cancelled
    running value retains it.

    This case disproves an earlier claim that the head was immune to the
    cancellation that affects the shared-cutpoint head; it is not.
    """
    first = torch.tensor([-1e20], dtype=torch.float64)
    gaps = torch.tensor([[1e20, 0.0]], dtype=torch.float64)
    p = transformation_log_probs(first, gaps).exp()[0]
    expected = torch.tensor([0.0, 1 / 2, 1 / 6, 1 / 3], dtype=torch.float64)
    torch.testing.assert_close(p, expected)


@pytest.mark.parametrize("magnitude", [1e8, 1e30, 1e300])
def test_normalization_holds_for_same_magnitude_parameters(magnitude):
    """A robustness check, not a proof of immunity: see the cancellation test above."""
    g = torch.Generator().manual_seed(0)
    first = torch.randn(32, generator=g, dtype=torch.float64) * magnitude
    gaps = torch.randn(32, 3, generator=g, dtype=torch.float64) * magnitude
    log_p = transformation_log_probs(first, gaps)  # validate=True must pass
    torch.testing.assert_close(log_p.exp().sum(1), torch.ones(32, dtype=torch.float64))


def test_nonfinite_output_is_reported():
    first = torch.tensor([float("nan")], dtype=torch.float64)
    gaps = torch.zeros(1, 2, dtype=torch.float64)
    with pytest.raises(FloatingPointError):
        transformation_log_probs(first, gaps)


def test_the_head_has_no_global_cutpoints_or_shared_score():
    model = OrdinalModel(3, 5, hidden_dims=(4,), head="cumulative")
    assert not hasattr(model, "cutpoints")
    with pytest.raises(AttributeError, match="no shared scalar score"):
        model.latent_score(torch.zeros(2, 3))


@pytest.mark.parametrize("loss_name", ["nll", "cumulative_bce", "rps"])
def test_fit_trains_the_cumulative_head_with_every_loss(loss_name):
    rng = np.random.default_rng(4)
    X = rng.normal(size=(150, 3))
    y = np.asarray([1, 2, 3, 4])[rng.integers(0, 4, 150)]
    result = fit(
        X[:100],
        y[:100],
        X[100:],
        y[100:],
        classes=[1, 2, 3, 4],
        head="cumulative",
        loss=loss_name,
        hidden_dims=(6,),
        epochs=4,
        patience=4,
        seed=0,
    )
    assert result.head == "cumulative"
    p = result.predictor.predict_proba(X)
    assert np.isfinite(p).all() and (p >= 0).all()
    np.testing.assert_allclose(p.sum(1), 1.0, atol=1e-6)


def test_checkpoint_round_trips_the_cumulative_head(tmp_path):
    torch.manual_seed(0)
    predictor = Predictor(OrdinalModel(3, 5, hidden_dims=(4,), head="cumulative"), (1, 2, 3, 4, 5))
    X = np.random.default_rng(5).normal(size=(8, 3))
    expected = predictor.predict_log_proba(X)
    save(predictor, tmp_path / "f.pt")
    restored = load(tmp_path / "f.pt")
    assert restored.model.head_name == "cumulative"
    np.testing.assert_array_equal(restored.predict_log_proba(X), expected)


def test_cumulative_is_registered():
    assert "cumulative" in HEADS
