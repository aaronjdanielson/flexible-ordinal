"""End-to-end checks of the configurable feature network in the CPU trainer."""

import numpy as np
import pytest
import torch
from torch import nn

from flexible_ordinal import HEADS, OrdinalModel, evaluate, fit, select_head


@pytest.fixture
def mixed():
    X = np.empty((24, 3), dtype=object)
    X[:, 0] = np.arange(24)
    X[:, 1] = np.tile(["north", "south", "west"], 8)
    X[:, 2] = 17.0
    X[17:, 1] = "new"
    y = np.arange(len(X)) % 3
    return X[:17], y[:17], X[17:], y[17:]


def test_mixed_training_learns_embeddings_and_gates(mixed):
    result = fit(
        *mixed,
        classes=[0, 1, 2],
        hidden_dims=8,
        n_layers=2,
        activation="gelu",
        normalization="layernorm",
        dropout=0.25,
        categorical_features={1: 4},
        feature_gates=[1, 0],
        epochs=3,
        batch_size=8,
        seed=31,
    )
    model = result.predictor.model
    assert model.hidden_dims == (8, 8)
    assert model.embeddings == {1: (3, 4)}
    np.testing.assert_array_equal(model.feature_mean, [8, 0, 17])
    np.testing.assert_allclose(model.feature_scale, [np.std(np.arange(17)), 1, 1])
    assert model.feature_gates == (1, 0)
    assert torch.count_nonzero(model.gate_logits) == 2
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(31)
        initial = OrdinalModel(3, 3, embeddings={1: (3, 4)})
    before = initial.embedding_layers["1"].weight
    after = model.embedding_layers["1"].weight
    assert (before[:3] != after[:3]).any(dim=1).all()
    assert torch.count_nonzero(after[3]) == 0
    assert evaluate(result.predictor, *mixed[2:])["nll"] == pytest.approx(
        min(row["valid_nll"] for row in result.history)
    )


def test_all_categorical_without_hidden_layers(mixed):
    X, y, V, v = mixed
    result = fit(
        X[:, 1:2],
        y,
        V[:, 1:2],
        v,
        classes=[0, 1, 2],
        hidden_dims=(),
        categorical_features={0: 3},
        epochs=1,
    )
    model = result.predictor.model
    assert model.feature_mean.item() == 0.0
    assert model.feature_scale.item() == 1.0
    assert np.isfinite(result.predictor.predict_proba(V[:, 1:2])).all()


@pytest.mark.parametrize(
    ("n", "size", "sizes"), [(17, 8, [8, 9]), (9, 8, [9]), (5, 2, [2, 3]), (8, 4, [4, 4])]
)
def test_batchnorm_uses_each_training_row_once_and_restores_buffers(monkeypatch, n, size, sizes):
    seen = []
    forward = OrdinalModel.forward

    def capture(model, rows):
        if model.training:
            seen.append(rows[:, 0].tolist())
        return forward(model, rows)

    monkeypatch.setattr(OrdinalModel, "forward", capture)
    X = np.arange(n).reshape(-1, 1)
    y = np.arange(n) % 2
    result = fit(
        X,
        y,
        X[:1],
        y[:1],
        classes=[0, 1],
        epochs=3,
        batch_size=size,
        hidden_dims=(6,),
        normalization="batchnorm",
        dropout=0.4,
        sample_weight=np.arange(1, n + 1),
        standardize=False,
    )
    for start in range(0, len(seen), len(sizes)):
        batches = seen[start : start + len(sizes)]
        assert [len(batch) for batch in batches] == sizes
        assert sorted(x for batch in batches for x in batch) == list(range(n))
    model = result.predictor.model
    assert not any(module.training for module in model.modules())
    bn = next(module for module in model.modules() if isinstance(module, nn.BatchNorm1d))
    assert bn.num_batches_tracked.item() == result.best_epoch * len(sizes)
    assert evaluate(result.predictor, X[:1], y[:1])["nll"] == pytest.approx(
        min(row["valid_nll"] for row in result.history)
    )
    np.testing.assert_array_equal(
        result.predictor.predict_proba(X), result.predictor.predict_proba(X)
    )


def test_batchnorm_rejects_batch_size_one(mixed):
    with pytest.raises(ValueError, match="batch_size"):
        fit(
            *mixed,
            classes=[0, 1, 2],
            categorical_features={1: 3},
            normalization="batchnorm",
            batch_size=1,
            epochs=1,
        )


def test_dropout_is_seeded_and_isolated_across_head_selection(mixed):
    options = {
        "classes": [0, 1, 2],
        "hidden_dims": (7,),
        "activation": "relu",
        "normalization": "layernorm",
        "feature_gates": True,
        "categorical_features": {1: 4},
        "dropout": 0.3,
        "epochs": 3,
        "seed": 2,
    }
    with torch.random.fork_rng(devices=[]):
        before = torch.random.get_rng_state()
        selected = select_head(*mixed, **options)
        assert torch.equal(before, torch.random.get_rng_state())
        assert set(selected.results) == set(HEADS)
        torch.rand(42)
        before = torch.random.get_rng_state()
        alone = fit(*mixed, head="s_concave", **options)
        assert torch.equal(before, torch.random.get_rng_state())
    assert selected.results["s_concave"].history == alone.history
    no_dropout = fit(*mixed, head="s_concave", **{**options, "dropout": 0.0})
    assert no_dropout.history != alone.history
