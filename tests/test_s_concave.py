"""The s-concave head: validity, the shape guarantee, its limits, and what it adds."""

import pytest
import torch
from torch.nn import functional as F

from flexible_ordinal import HEADS, OrdinalModel, Predictor, load, save
from flexible_ordinal.heads import log_concave_log_probs, s_concave_log_probs
from flexible_ordinal.train import _parameter_groups


def _parameters(rows, n_classes, scale=1.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    out = torch.randn(rows, n_classes - 1, generator=g, dtype=torch.float64) * scale
    return out[:, 0], out[:, 1:]


def _inverse_softplus(y):
    return y + torch.log(-torch.expm1(-y))  # log(expm1(y)) without overflow


def _parameters_for(log_p, shape):
    """Head parameters reproducing a strictly s-concave distribution exactly.

    With the weights normalized to a maximum of one, w = (q^s - 1) / s is the
    concave sequence the head builds; its slopes give the head's outputs.
    """
    log_q = log_p - log_p.max(dim=1, keepdim=True).values
    w = torch.expm1(shape * log_q) / shape
    slopes = w.diff(dim=1)
    decrements = slopes[:, :-1] - slopes[:, 1:]
    assert (decrements > 0).all(), "target is not strictly s-concave for this shape"
    return slopes[:, 0], _inverse_softplus(decrements)


def _is_unimodal(log_p):
    steps = torch.sign(log_p.exp().diff(dim=1))
    fell = torch.cummax((steps < 0).int(), dim=1).values.bool()
    return not (fell & (steps > 0)).any()


@pytest.mark.parametrize("n_classes", [2, 3, 5, 9])
@pytest.mark.parametrize("shape", [-1e-12, -0.1, -1.0, -50.0])
@pytest.mark.parametrize("scale", [1.0, 20.0])
def test_arbitrary_parameters_give_a_valid_unimodal_distribution(n_classes, shape, scale):
    log_p = s_concave_log_probs(*_parameters(128, n_classes, scale), shape)
    assert log_p.shape == (128, n_classes)
    assert torch.isfinite(log_p).all() and (log_p <= 0).all()
    torch.testing.assert_close(log_p.exp().sum(1), torch.ones(128, dtype=torch.float64))
    assert _is_unimodal(log_p)


@pytest.mark.parametrize("shape", [-0.1, -1.0, -3.0])
def test_every_distribution_is_s_concave(shape):
    """p^s is convex in the rank (s < 0); normalizing p only rescales p^s."""
    log_p = s_concave_log_probs(*_parameters(256, 7, seed=1), shape)
    # Divide by the smallest probability first, so that p^s cannot overflow.
    powered = torch.exp(shape * (log_p - log_p.min(dim=1, keepdim=True).values))
    assert (powered.diff(n=2, dim=1) >= -1e-9).all()


def test_the_zero_limit_is_the_log_concave_head():
    first, raw = _parameters(64, 9, scale=3.0, seed=2)
    torch.testing.assert_close(
        s_concave_log_probs(first, raw, -1e-12),
        log_concave_log_probs(first, raw),
        rtol=1e-9,  # the gap is about |s| w^2 / 2
        atol=0,
    )


@pytest.mark.parametrize("shape", [-0.3, -1.0, -4.0])
def test_it_reconstructs_any_strictly_s_concave_distribution(shape):
    g = torch.Generator().manual_seed(4)
    # A strictly convex positive sequence h gives the s-concave p = h^(1/s).
    slopes = torch.sort(torch.randn(64, 6, generator=g, dtype=torch.float64), dim=1).values
    h = torch.cat([torch.zeros(64, 1, dtype=torch.float64), slopes.cumsum(1)], 1)
    h = h - h.min(dim=1, keepdim=True).values + 0.5
    log_target = torch.log(h) / shape
    target = log_target - log_target.logsumexp(1, keepdim=True)
    torch.testing.assert_close(s_concave_log_probs(*_parameters_for(target, shape), shape), target)


def test_more_negative_shapes_reach_every_strictly_unimodal_distribution():
    """Any strictly unimodal distribution is s-concave once s is negative enough."""
    g = torch.Generator().manual_seed(6)
    for _ in range(20):
        mode = int(torch.randint(0, 7, (1,), generator=g))
        rise = torch.rand(mode, generator=g, dtype=torch.float64) + 0.05
        fall = torch.rand(6 - mode, generator=g, dtype=torch.float64) + 0.05
        log_w = torch.cat([torch.zeros(1, dtype=torch.float64), torch.cat([rise, -fall]).cumsum(0)])
        target = (log_w - log_w.logsumexp(0))[None, :]
        shape = -1.0
        while True:
            try:
                parameters = _parameters_for(target, shape)
                break
            except AssertionError:
                shape *= 2
                assert shape > -1e3, "no shape found"
        # Shapes far from log-concave need very negative s and weights of order
        # 1e9, so this end of the family is ill-conditioned: reachable, but not a
        # region training will easily find.
        torch.testing.assert_close(
            s_concave_log_probs(*parameters, shape), target, rtol=1e-5, atol=0
        )


def test_it_fits_a_polynomial_tail_that_the_log_concave_head_cannot():
    """p proportional to (1 + |k - mode|)^-2 is not log-concave but is s-concave at s = -1."""
    distance = (torch.arange(7, dtype=torch.float64) - 3).abs()
    target = (-2 * torch.log1p(distance))[None, :]
    target = target - target.logsumexp(1, keepdim=True)
    assert (target.diff(n=2, dim=1) > 0).any()  # violates log-concavity
    torch.testing.assert_close(s_concave_log_probs(*_parameters_for(target, -1.0), -1.0), target)


def test_the_family_is_closed_under_reversing_the_order():
    log_p = s_concave_log_probs(*_parameters(64, 7, scale=2.0, seed=5), -0.7)
    reversed_log_p = log_p.flip(1)
    torch.testing.assert_close(
        s_concave_log_probs(*_parameters_for(reversed_log_p, -0.7), -0.7), reversed_log_p
    )


def test_a_per_row_shape_is_accepted():
    first, raw = _parameters(3, 5, seed=7)
    shapes = torch.tensor([-0.1, -1.0, -5.0], dtype=torch.float64)
    together = s_concave_log_probs(first, raw, shapes)
    for row in range(3):
        torch.testing.assert_close(
            together[row : row + 1],
            s_concave_log_probs(first[row : row + 1], raw[row : row + 1], shapes[row]),
        )


@pytest.mark.parametrize("magnitude", [1e8, 1e30, 1e300])
@pytest.mark.parametrize("shape", [-1e-12, -0.5])
def test_normalization_holds_for_extreme_parameters(magnitude, shape):
    first = torch.tensor([1.0, -1.0], dtype=torch.float64) * magnitude
    raw = torch.tensor([[1.0, -1.0, 1.0], [-1.0, 1.0, 1.0]], dtype=torch.float64) * magnitude
    log_p = s_concave_log_probs(first, raw, shape)
    torch.testing.assert_close(log_p.exp().sum(1), torch.ones(2, dtype=torch.float64))


def test_gradients_stay_finite_at_extreme_parameters():
    first, raw = _parameters(16, 5, scale=1e4)
    first.requires_grad_()
    raw.requires_grad_()
    raw_shape = torch.tensor(0.3, dtype=torch.float64, requires_grad=True)
    log_p = s_concave_log_probs(first, raw, -F.softplus(raw_shape))
    log_p[torch.arange(16), torch.arange(16) % 5].sum().backward()
    for parameter in (first, raw, raw_shape):
        assert torch.isfinite(parameter.grad).all()


def test_nonfinite_output_is_reported():
    first = torch.tensor([float("nan")], dtype=torch.float64)
    raw = torch.zeros(1, 1, dtype=torch.float64)
    with pytest.raises(FloatingPointError, match="S-concave head"):
        s_concave_log_probs(first, raw, -0.5)


@pytest.mark.parametrize("shape", [0.0, 0.5])
def test_a_nonnegative_shape_is_rejected(shape):
    first, raw = _parameters(2, 4)
    with pytest.raises(ValueError, match="must be negative"):
        s_concave_log_probs(first, raw, shape)


def test_the_shape_is_global_negative_and_not_weight_decayed():
    model = OrdinalModel(3, 5, (8,), head="s_concave")
    shape = model.head.shape
    assert shape.dtype == torch.float64 and shape.ndim == 0 and shape < 0
    torch.testing.assert_close(shape, -F.softplus(torch.tensor(-2.0, dtype=torch.float64)))
    decayed, undecayed = _parameter_groups(model, 1e-4)
    assert [id(p) for p in undecayed["params"]] == [id(model.head.raw_shape)]
    assert all(p is not model.head.raw_shape for p in decayed["params"])


def test_the_head_has_no_cutpoints_or_shared_score():
    model = OrdinalModel(3, 4, (8,), head="s_concave")
    assert not hasattr(model, "cutpoints")
    with pytest.raises(AttributeError, match="no shared scalar score"):
        model.latent_score(torch.zeros(2, 3))


def test_checkpoint_round_trips_the_s_concave_head(tmp_path):
    torch.manual_seed(0)
    model = OrdinalModel(3, 5, (8,), head="s_concave")
    with torch.no_grad():
        model.head.raw_shape.fill_(1.5)
    predictor = Predictor(model, (1, 2, 3, 4, 5))
    X = torch.randn(10, 3, generator=torch.Generator().manual_seed(3)).numpy()
    save(predictor, tmp_path / "s_concave.pt")
    restored = load(tmp_path / "s_concave.pt")
    assert restored.model.head_name == "s_concave"
    torch.testing.assert_close(restored.model.head.shape, model.head.shape, rtol=0, atol=0)
    torch.testing.assert_close(
        torch.from_numpy(restored.predict_log_proba(X)),
        torch.from_numpy(predictor.predict_log_proba(X)),
        rtol=0,
        atol=0,
    )


def test_s_concave_is_registered():
    assert "s_concave" in HEADS
