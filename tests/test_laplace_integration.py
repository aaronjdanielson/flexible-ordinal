"""Conditional head inference across splitting, selection, sampling and persistence."""

import numpy as np
import pytest
import torch
from torch import nn

from flexible_ordinal import LaplaceConfig, OrdinalClassifier, fit, load, save, select_head
from flexible_ordinal.datasets import stratified_split


def test_internal_split_uses_the_training_rows_and_preserves_the_point_fit():
    X = np.random.default_rng(41).normal(size=(48, 2))
    y = np.arange(len(X)) % 3
    w = np.linspace(0.1, 2.0, len(X))
    config = LaplaceConfig(prior_scale=0.6)
    options = dict(hidden_dims=(4,), epochs=3, head="continuation", loss="rps")
    estimator = OrdinalClassifier(
        **options, validation_fraction=0.25, random_state=7, laplace=config
    ).fit(X, y, sample_weight=w)
    train, valid = stratified_split(y, (0, 1, 2), (0.75, 0.25), seed=7)
    splits = X[train], y[train], X[valid], y[valid]
    kwargs = dict(
        **options, classes=[0, 1, 2], seed=7, sample_weight=w[train], sample_weight_valid=w[valid]
    )
    point = fit(*splits, **kwargs)
    explicit = fit(*splits, **kwargs, laplace=config)
    assert estimator.posterior_ is estimator.predictor_.posterior
    assert estimator.posterior_.prior_scale == 0.6
    assert estimator.posterior_.n_observations == len(train)
    torch.testing.assert_close(estimator.posterior_.mode, explicit.predictor.posterior.mode)
    torch.testing.assert_close(
        estimator.posterior_.precision_cholesky, explicit.predictor.posterior.precision_cholesky
    )
    assert estimator.history_ == point.history == explicit.history
    np.testing.assert_array_equal(estimator.predict_proba(X), point.predictor.predict_proba(X))
    np.testing.assert_array_equal(
        estimator.sample(X, 7, seed=2), point.predictor.sample(X, 7, seed=2)
    )


def test_only_the_winning_head_receives_a_posterior():
    X = np.random.default_rng(5).normal(size=(36, 2))
    y = np.arange(len(X)) % 3
    splits = X[:30], y[:30], X[30:], y[30:]
    options = dict(
        classes=[0, 1, 2], heads=["adjacent", "continuation"], hidden_dims=(3,), epochs=3
    )
    plain = select_head(*splits, **options)
    selection = select_head(*splits, **options, laplace=True)
    assert selection.scores == plain.scores
    assert selection.head == plain.head
    for name, result in selection.results.items():
        assert (result.predictor.posterior is not None) == (name == selection.head)
    assert selection.predictor.posterior.n_observations == 30


def test_draws_share_a_head_across_batches_but_have_independent_outcome_noise():
    # Training at x=0 leaves the slope at its prior. At x=8 the uncertain
    # slope gives repeated rows highly correlated, yet distinct, outcomes.
    X = np.zeros((16, 1))
    classes = ["no", "yes"]
    model = OrdinalClassifier(
        classes=classes, hidden_dims=(), epochs=2, laplace=LaplaceConfig(prior_scale=1.0)
    ).fit(X, classes * 8)
    rows = [[8.0], [8.0]]
    options = dict(n_draws=512, seed=17, batch_size=1)
    before = torch.random.get_rng_state()
    probabilities = model.sample_posterior_proba(rows, **options)
    draws = model.sample_posterior_predictive(rows, **options)
    assert torch.equal(before, torch.random.get_rng_state())
    assert probabilities.shape == (2, 512, 2)
    assert draws.shape == (2, 512) and set(draws.ravel()) == set(classes)
    np.testing.assert_allclose(probabilities.sum(axis=2), 1.0)
    np.testing.assert_allclose(probabilities[0], probabilities[1])
    assert probabilities[0, :, 1].std() > 0.25
    np.testing.assert_allclose(
        model.predict_posterior_proba(rows, **options), probabilities.mean(axis=1)
    )
    assert 0.75 < np.mean(draws[0] == draws[1]) < 1.0
    np.testing.assert_array_equal(
        draws, model.predictor_.sample_posterior_predictive(rows, **options)
    )
    # The row batches consume one uniform stream in row order.
    np.testing.assert_array_equal(
        draws, model.sample_posterior_predictive(rows, n_draws=512, seed=17)
    )


def test_custom_encoder_and_unseen_categories_survive_posterior_reload(tmp_path):
    X = [[i, "east" if i % 2 else "west"] for i in range(30)]
    rows = [[2, "east"], [3, "new"]]
    encoder = nn.Sequential(nn.Linear(4, 3), nn.BatchNorm1d(3), nn.Tanh())
    estimator = OrdinalClassifier(
        encoder=encoder,
        categorical_features={1: 3},
        feature_gates=True,
        laplace=True,
        epochs=3,
        head="adjacent",
    ).fit(X, np.arange(30) % 3)
    path = tmp_path / "conditional.pt"
    save(estimator.predictor_, path)
    restored = load(path, encoder=encoder)
    for method in ("sample_posterior_predictive", "sample_posterior_proba"):
        expected = getattr(estimator, method)(rows, n_draws=17, seed=3)
        np.testing.assert_array_equal(getattr(restored, method)(rows, n_draws=17, seed=3), expected)


def test_point_model_requires_opt_in_for_posterior_predictions():
    model = OrdinalClassifier(epochs=1).fit(np.arange(24).reshape(-1, 1), np.arange(24) % 2)
    assert model.posterior_ is None
    with pytest.raises(ValueError, match="No head posterior"):
        model.sample_posterior_predictive([[1.0]], seed=5)
