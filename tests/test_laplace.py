"""Independent checks of the head posterior, its curvature and its samples."""

from copy import deepcopy

import numpy as np
import pytest
import torch
from torch import nn

from flexible_ordinal import HEADS, LaplaceConfig, OrdinalModel, Predictor, fit


def test_binary_logistic_map_precision_weights_and_correlated_draws():
    # Every x value occurs in pairs with opposite labels and equal weights.
    # The MAP is exactly zero. Both intercept and slope have prior precision 4.
    X = np.repeat([0.0, 1.0, 3.0], 2).reshape(-1, 1)
    y = [0, 1] * 3
    weights = np.repeat([1.0, 2.0, 3.0], 2)
    design = np.column_stack([X, np.ones(len(y))])
    info = design.T @ ((weights / weights.mean())[:, None] * design) / 4.0
    expected = 4.0 * np.eye(2) + info
    predictor = Predictor(OrdinalModel(1, 2, ()), (0, 1))
    config = LaplaceConfig(prior_scale=0.5)
    post = predictor.fit_laplace(X, y, sample_weight=weights, config=config)
    np.testing.assert_allclose(post.mode, 0, atol=1e-6)
    L = post.precision_cholesky
    np.testing.assert_allclose(L @ L.T, expected, atol=1e-8)
    # Wrong triangular orientation would not reproduce a correlated Gaussian.
    draws = post.sample_parameters(80_000, seed=23)
    np.testing.assert_allclose(np.cov(draws.T), np.linalg.inv(expected), atol=0.002)
    rescaled = predictor.fit_laplace(X, y, sample_weight=13 * weights, config=config)
    torch.testing.assert_close(rescaled.precision_cholesky, L)
    doubled = predictor.fit_laplace(
        np.vstack([X, X]), y * 2, sample_weight=np.tile(weights, 2), config=config
    )
    L2 = doubled.precision_cholesky
    np.testing.assert_allclose(L2 @ L2.T, 4.0 * np.eye(2) + 2 * info, atol=1e-8)


def test_predictive_probability_against_one_dimensional_quadrature():
    # With all inputs zero, only the intercept enters the binary likelihood.
    X = np.zeros((100, 1))
    predictor = Predictor(OrdinalModel(1, 2, ()), (0, 1))
    post = predictor.fit_laplace(X, [1] * 70 + [0] * 30)
    b = post.mode[-1].item()
    prob = 1 / (1 + np.exp(-b))
    assert abs(100 * prob - 70 + b) < 1e-5
    grid = np.linspace(-10, 10, 40_001)
    mass = np.exp(70 * grid - 100 * np.logaddexp(0, grid) - grid**2 / 2)
    exact = np.average(1 / (1 + np.exp(-grid)), weights=mass)
    estimated = predictor.predict_posterior_proba([[0]], 10_000, seed=10)[0, 1]
    assert abs(estimated - exact) < 0.003


def test_ordinal_curvature_matches_finite_differences_of_categorical_log_likelihood():
    X = np.linspace(-1, 1, 24)[:, None]
    y = np.arange(24) % 4
    post = Predictor(OrdinalModel(1, 4, ()), (0, 1, 2, 3)).fit_laplace(X, y)
    mode = post.mode.numpy()

    def objective(t):
        # Independent formula. The packed vector contains two raw gaps, slope, bias.
        thresholds = np.r_[0.0, np.logaddexp(0, t[:2]).cumsum()]
        cdf = 1 / (1 + np.exp(X * t[2] + t[3] - thresholds))
        p = np.diff(cdf, axis=1, prepend=0.0, append=1.0)
        return -np.log(p[np.arange(len(y)), y]).sum() + t @ t / 2

    h = 3e-4
    H = np.empty((4, 4))
    for i, a in enumerate(h * np.eye(4)):
        for j, b in enumerate(h * np.eye(4)):
            H[i, j] = (
                objective(mode + a + b)
                - objective(mode + a - b)
                - objective(mode - a + b)
                + objective(mode - a - b)
            ) / (4 * h**2)
    L = post.precision_cholesky
    np.testing.assert_allclose(L @ L.T, H, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("head", list(HEADS))
def test_draws_reconstruct_each_head_and_leave_the_point_fit_intact(head):
    # Unequal counts give a unique modal category for the s-concave head.
    X = np.zeros((42, 1))
    y = np.repeat([0, 1, 2], [5, 30, 7])
    result = fit(X, y, X, y, classes=(0, 1, 2), head=head, hidden_dims=(), epochs=2)
    predictor = result.predictor
    before = deepcopy(predictor.model.state_dict())
    posterior = predictor.fit_laplace(X, y)
    rows = np.array([[0.1], [0.5], [-1.1]])
    draws = predictor.sample_posterior_proba(rows, n_draws=5, seed=13)
    np.testing.assert_allclose(draws.sum(2), 1.0, atol=1e-10)
    reference = deepcopy(predictor.model.head).double()
    encoded = predictor.model.shared_features(torch.from_numpy(rows)).double()
    for j, theta in enumerate(posterior.sample_parameters(5, seed=13)):
        nn.utils.vector_to_parameters(theta.clone(), reference.parameters())
        expected = reference(encoded).detach().exp()
        np.testing.assert_allclose(draws[:, j], expected, rtol=1e-10, atol=1e-12)
    for key, value in predictor.model.state_dict().items():
        assert torch.equal(value, before[key])


def test_zero_weight_rows_count_as_absent():
    # Mean-one scaling over every row would double the evidence of the rest.
    rng = np.random.default_rng(3)
    X = rng.normal(size=(40, 1))
    y = (X[:, 0] + rng.logistic(size=40) > 0).astype(int)
    w = np.tile([0.0, 1.0, 2.0, 3.0], 10)
    predictor = Predictor(OrdinalModel(1, 2, ()), (0, 1))
    full = predictor.fit_laplace(X, y, sample_weight=w)
    kept = predictor.fit_laplace(X[w > 0], y[w > 0], sample_weight=w[w > 0])
    assert full.n_observations == kept.n_observations == 30
    torch.testing.assert_close(full.mode, kept.mode)
    torch.testing.assert_close(full.precision_cholesky, kept.precision_cholesky)


@pytest.mark.parametrize("scale", [0, -1, np.inf, np.nan, True])
def test_invalid_prior(scale):
    with pytest.raises(ValueError, match="prior_scale"):
        LaplaceConfig(prior_scale=scale)


def test_invalid_options_and_failed_refit_preserve_previous_posterior():
    X, y = np.ones((20, 1)), [1] * 18 + [0] * 2
    p = Predictor(OrdinalModel(1, 2, ()), (0, 1))
    posterior = p.fit_laplace(X, y)
    with pytest.raises(ValueError, match="dense"):
        p.fit_laplace(X, y, config=LaplaceConfig(max_parameters=1))
    with pytest.raises(RuntimeError, match="converge"):
        p.fit_laplace(X, y, config=LaplaceConfig(max_iter=1))
    assert p.posterior is posterior
    with pytest.raises(ValueError, match="n_draws"):
        p.sample_posterior_proba(X, 0)
    with pytest.raises(TypeError, match="laplace"):
        fit(X, y, X, y, classes=(0, 1), laplace="yes")


def test_s_concave_refuses_a_nonsmooth_mode():
    model = OrdinalModel(1, 2, (), head="s_concave")
    with torch.no_grad():
        for param in model.head.parameters():
            param.zero_()
    with pytest.raises(RuntimeError, match="modal tie"):
        Predictor(model, (0, 1)).fit_laplace([[0], [0]], [0, 1])
