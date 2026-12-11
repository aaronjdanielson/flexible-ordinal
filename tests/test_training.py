import numpy as np
import pytest
import torch

from flexible_ordinal import evaluate, fit, load, save
from flexible_ordinal.data import class_order, features, labels


@pytest.fixture(scope="module")
def trained():
    torch.set_num_threads(1)
    rng = np.random.default_rng(11)
    X = rng.normal(size=(900, 2)).astype(np.float32)
    X[:, 1] = 7.0  # Constant feature must be safe to standardize.
    latent = 0.5 + 2.5 * X[:, 0] + rng.logistic(size=len(X))
    y = np.array([10, 20, 30])[np.searchsorted([0.0, 1.2], latent)]
    result = fit(
        X[:600],
        y[:600],
        X[600:750],
        y[600:750],
        classes=[10, 20, 30],
        hidden_dims=(),
        epochs=60,
        learning_rate=0.05,
        patience=10,
        batch_size=128,
        weight_decay=0,
        seed=8,
    )
    return result, X, y


def test_learning_scaling_and_best_checkpoint(trained):
    result, X, y = trained
    model = result.predictor.model
    np.testing.assert_allclose(model.feature_mean.numpy(), X[:600].mean(0), atol=1e-6)
    assert model.feature_scale[1] == 1
    valid_nll = evaluate(result.predictor, X[600:750], y[600:750])["nll"]
    losses = [row["valid_nll"] for row in result.history]
    assert valid_nll == pytest.approx(min(losses), abs=1e-6)
    assert result.best_epoch == int(np.argmin(losses)) + 1
    empirical = np.array([(y[:600] == label).mean() for label in [10, 20, 30]])
    test_ranks = np.searchsorted([10, 20, 30], y[750:])
    constant_nll = -np.log(empirical[test_ranks]).mean()
    assert evaluate(result.predictor, X[750:], y[750:])["nll"] < constant_nll - 0.1


def test_checkpoint_preserves_predictions_scaling_and_order(trained, tmp_path):
    result, X, _ = trained
    path = tmp_path / "model.pt"
    save(result.predictor, path)
    restored = load(path)
    assert restored.classes == (10, 20, 30)
    np.testing.assert_array_equal(
        restored.predict_log_proba(X),
        result.predictor.predict_log_proba(X),
    )


def test_seed_is_reproducible_and_does_not_reset_caller_rng():
    X = np.arange(24, dtype=np.float32).reshape(12, 2)
    y = np.tile(["b", "a", "c"], 4)
    args = dict(classes=["b", "a", "c"], epochs=3, hidden_dims=(4,), seed=4)
    before = torch.random.get_rng_state()
    first = fit(X, y, X, y, **args)
    assert torch.equal(torch.random.get_rng_state(), before)
    second = fit(X, y, X, y, **args)
    assert first.history == second.history
    np.testing.assert_array_equal(
        first.predictor.predict_proba(X),
        second.predictor.predict_proba(X),
    )


@pytest.mark.parametrize("X", [[[float("nan")]], [[float("inf")]], [["red"]], [1.0, 2.0]])
def test_bad_features_are_rejected(X):
    with pytest.raises(ValueError):
        features(X)


def test_bad_labels_and_class_orders_are_rejected():
    with pytest.raises(ValueError):
        class_order([1, 1, 2])
    with pytest.raises(ValueError):
        labels(["missing"], ("a", "b"), 1)
    with pytest.raises(ValueError, match="Every declared category"):
        fit([[0.0], [1.0]], [1, 1], [[0.0]], [1], classes=[1, 2], epochs=1)
