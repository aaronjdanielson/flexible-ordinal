"""Residual feature networks across model selection and checkpoint versions."""

import numpy as np
import pytest
import torch

from flexible_ordinal import OrdinalClassifier, load, save


def test_residual_head_selection_and_reload_with_mixed_features(tmp_path):
    X = [[i / 10, "north" if i % 2 else "south"] for i in range(24)]
    y = np.arange(len(X)) % 3
    valid = [[0.4, "north"], [0.6, "south"], [1.0, "new"]]
    estimator = OrdinalClassifier(
        head=["proportional_odds", "continuation"],
        categorical_features={1: 3},
        feature_gates=[1],
        hidden_dims=(8, 8, 4),  # encoded width 4, then projection, identity, projection
        residual=True,
        normalization="batchnorm",
        dropout=0.2,
        epochs=3,
        batch_size=8,
    ).fit(X, y, X_val=valid, y_val=[0, 1, 2])
    assert estimator.predictor_.model.residual is True
    assert -estimator.score(valid, [0, 1, 2]) == pytest.approx(min(estimator.head_scores_.values()))
    path = tmp_path / "residual.pt"
    save(estimator.predictor_, path)
    restored = load(path)
    assert restored.model.residual is True
    np.testing.assert_array_equal(
        restored.predict_log_proba(valid), estimator.predict_log_proba(valid)
    )


def test_nonresidual_networks_round_trip(tmp_path):
    X = np.arange(48).reshape(24, 2)
    estimator = OrdinalClassifier(hidden_dims=(2, 2), activation="tanh", epochs=1)
    estimator.fit(X, np.arange(len(X)) % 3)
    path = tmp_path / "plain.pt"
    save(estimator.predictor_, path)
    checkpoint = torch.load(path, weights_only=True)
    assert checkpoint["format_version"] == 3
    assert checkpoint["mlp"]["residual"] is False
    restored = load(path)
    assert restored.model.residual is False
    np.testing.assert_array_equal(restored.predict_log_proba(X), estimator.predict_log_proba(X))


def test_clone_preserves_residual_option():
    clone = pytest.importorskip("sklearn.base").clone
    estimator = OrdinalClassifier().set_params(residual=True)
    assert clone(estimator).residual is True
