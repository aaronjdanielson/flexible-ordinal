"""The proportional-odds head starts at the training category frequencies."""

import numpy as np
import pytest
import torch

from flexible_ordinal import OrdinalClassifier, OrdinalModel, fit
from flexible_ordinal.train import _start_at_frequencies


def _data(n_classes, n=300, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 3))
    # Unequal shares, every category present.
    y = np.minimum(rng.geometric(0.45, size=n) - 1, n_classes - 1)
    y[:n_classes] = np.arange(n_classes)
    return X, y


def _initial_fit(X, y, n_classes, **options):
    """A fit whose single Adam step is too small to move the predictions measurably."""
    return fit(
        X, y, X, y, classes=list(range(n_classes)), epochs=1, learning_rate=1e-12, **options
    ).predictor


@pytest.mark.parametrize("n_classes", [2, 3, 5])
def test_initial_predictions_are_the_training_frequencies(n_classes):
    X, y = _data(n_classes)
    proba = _initial_fit(X, y, n_classes).predict_proba(X)
    frequencies = np.bincount(y, minlength=n_classes) / len(y)
    np.testing.assert_allclose(proba, np.broadcast_to(frequencies, proba.shape), atol=1e-6)


def test_weighted_fits_start_at_the_weighted_frequencies():
    X, y = _data(4)
    w = np.random.default_rng(1).uniform(0.2, 3.0, size=len(y))
    proba = _initial_fit(X, y, 4, sample_weight=w).predict_proba(X[:5])
    frequencies = np.bincount(y, weights=w, minlength=4) / w.sum()
    np.testing.assert_allclose(proba, np.broadcast_to(frequencies, proba.shape), atol=1e-6)


def test_frequency_init_can_be_turned_off():
    X, y = _data(4)
    proba = _initial_fit(X, y, 4, frequency_init=False).predict_proba(X)
    assert np.ptp(proba[:, 0]) > 1e-3  # the random score layer varies across rows


def test_other_heads_ignore_it():
    X, y = _data(4)
    for head in ("softmax", "adjacent"):
        on = _initial_fit(X, y, 4, head=head).predict_proba(X)
        off = _initial_fit(X, y, 4, head=head, frequency_init=False).predict_proba(X)
        np.testing.assert_array_equal(on, off)


def test_the_estimator_passes_it_through():
    X, y = _data(3)
    model = OrdinalClassifier(epochs=1, learning_rate=1e-12).fit(X, y, X_val=X, y_val=y)
    frequencies = np.bincount(y) / len(y)
    np.testing.assert_allclose(model.predict_proba(X[:4]), np.tile(frequencies, (4, 1)), atol=1e-6)
    assert OrdinalClassifier(frequency_init=False).get_params()["frequency_init"] is False


def test_tiny_category_shares_give_finite_parameters():
    """Cumulative logits are formed from both tails, so a 1e-12 share keeps a positive gap."""
    model = OrdinalModel(2, 4, hidden_dims=(), dtype=torch.float64)
    ranks = torch.tensor([0, 1, 2, 3])
    weights = torch.tensor([1.0, 1e-12, 1.0, 1e-12], dtype=torch.float64)
    _start_at_frequencies(model.head, ranks, weights, 4)
    assert torch.isfinite(model.head.raw_gaps).all()
    with torch.no_grad():
        p = model(torch.zeros(1, 2, dtype=torch.float64)).exp()[0]
    np.testing.assert_allclose(p, (weights / weights.sum()).numpy(), rtol=1e-4, atol=1e-15)


def test_a_non_boolean_is_rejected():
    X, y = _data(3)
    with pytest.raises(ValueError, match="frequency_init must be True or False"):
        fit(X, y, X, y, classes=[0, 1, 2], frequency_init="yes")
