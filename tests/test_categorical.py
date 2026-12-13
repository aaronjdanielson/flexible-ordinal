"""Raw feature handling across splitting, model selection and prediction."""

import numpy as np
import pytest
import torch

from flexible_ordinal import OrdinalClassifier, fit, load, save
from flexible_ordinal.datasets import stratified_split


def test_internal_split_learns_only_training_levels_without_mutating_rows():
    y = np.tile([0, 1, 2], 12)
    train, valid = stratified_split(y, [0, 1, 2], (0.75, 0.25), seed=9)
    rows = [[i / 10, f"shop_{i}", 10 * (i % 2)] for i in range(len(y))]
    original = [row.copy() for row in rows]
    estimator = OrdinalClassifier(
        validation_fraction=0.25,
        random_state=9,
        categorical_features={1: 4, 2: 2},
        feature_gates=True,
        epochs=2,
    ).fit(rows, y)
    categories = estimator.predictor_.categories
    assert set(categories.codes[1]) == {rows[i][1] for i in train}
    assert set(categories.codes[2]) == {0, 10}
    assert categories.embeddings == {1: (len(train), 4), 2: (2, 2)}
    unseen = [rows[i] for i in valid]
    assert (categories.transform(unseen)[:, 1] == len(train)).all()
    proba = estimator.predict_proba([[1.5, unseen[0][1], 0], [1.5, "new", 0]])
    np.testing.assert_array_equal(proba[0], proba[1])
    assert rows == original


def test_named_columns_and_checkpoint_round_trip(tmp_path):
    pd = pytest.importorskip("pandas")
    y = np.tile([0, 1, 2], 16)
    X = pd.DataFrame(
        {
            "price": np.arange(len(y)) + 0.5,
            "store": pd.Categorical(["abc", "def"] * 20 + ["new"] * 8),
            "item": np.tile([12, 200, 900], 16),
        },
        index=np.arange(100, 100 + len(y)),
    )
    original = X.copy()
    train, valid = X.iloc[:40], X.iloc[40:]
    estimator = OrdinalClassifier(
        head=["proportional_odds", "continuation"],
        hidden_dims=8,
        n_layers=3,
        normalization="batchnorm",
        activation="gelu",
        dropout=0.2,
        categorical_features={"item": np.int64(3), "store": 4},
        feature_gates=["store", "price"],
        epochs=3,
        batch_size=13,
    ).fit(train, y[:40], X_val=valid, y_val=y[40:])
    assert estimator.n_features_in_ == 3
    path = tmp_path / "mixed.pt"
    save(estimator.predictor_, path)
    restored = load(path)
    assert restored.categories.codes[1] == {"abc": 0, "def": 1}
    assert restored.categories.names == tuple(X.columns)
    assert restored.model.feature_gates == (1, 0)
    assert restored.model.hidden_dims == (8, 8, 8)
    assert restored.model.embeddings == {1: (2, 4), 2: (3, 3)}
    assert restored.model.normalization == "batchnorm"
    assert restored.model.activation == "gelu"
    assert restored.model.dropout == 0.2
    assert not any(module.training for module in restored.model.modules())
    for key, value in estimator.predictor_.model.state_dict().items():
        assert torch.equal(value, restored.model.state_dict()[key])
    np.testing.assert_array_equal(restored.predict_log_proba(X), estimator.predict_log_proba(X))
    with pytest.raises(ValueError, match="feature names"):
        restored.predict_proba(X.iloc[:, ::-1])
    with pytest.raises(ValueError, match="Expected 3 features"):
        restored.predict_proba(X.to_numpy()[:, :2])
    pd.testing.assert_frame_equal(original, X)


def test_named_gates_and_categories_through_clone_and_internal_split():
    pd = pytest.importorskip("pandas")
    clone = pytest.importorskip("sklearn.base").clone
    X = pd.DataFrame({"age": range(30), "city": ["a", "b", "c"] * 10}, index=range(60, 90))
    y = np.arange(30) % 3
    estimator = OrdinalClassifier(
        n_layers=1, feature_gates=["city"], categorical_features={"city": 5}, epochs=2
    )
    model = clone(estimator).fit(X, y)
    assert estimator.get_params() == model.get_params()
    assert model.predictor_.model.feature_gates == (1,)
    assert model.predictor_.model.embeddings == {1: (3, 5)}
    assert np.isfinite(model.score(X, y))
    with pytest.raises(ValueError, match="more than once"):
        model.set_params(categorical_features={"city": 4, 1: 5}).fit(X, y)
    with pytest.raises(ValueError, match="exactly one column"):
        estimator.fit(X.rename(columns={"age": "city"}), y)


def test_numeric_category_ids_are_recoded_before_casting_to_float(tmp_path):
    # These two distinct integer IDs collapse to the same number in float64.
    ids = [2**60, 2**60 + 1]
    X = np.asarray([[i, ids[i % 2]] for i in range(20)], dtype=np.int64)
    y = np.arange(len(X)) % 2
    result = fit(X, y, X, y, classes=[0, 1], categorical_features={np.int64(1): 3}, epochs=1)
    save(result.predictor, tmp_path / "ids.pt")
    predictor = load(tmp_path / "ids.pt")
    assert predictor.categories.codes[1] == {ids[0]: 0, ids[1]: 1}
    assert predictor.categories.transform(X)[:, 1].tolist() == y.tolist()


@pytest.mark.parametrize(
    "options, error",
    [
        ({"categorical_features": [1]}, "map columns"),
        ({"categorical_features": {1: 0}}, "positive integer"),
        ({"categorical_features": {1: 2.5}}, "positive integer"),
        ({"categorical_features": {"city": 3}}, "DataFrame"),
        ({"categorical_features": {-1: 2}}, "index"),
        ({"feature_gates": [2]}, "index"),
        ({"feature_gates": "city"}, "sequence"),
        ({"feature_gates": ["city"]}, "DataFrame"),
    ],
)
def test_invalid_columns_and_embedding_widths(options, error):
    with pytest.raises(ValueError, match=error):
        OrdinalClassifier(**options).fit(np.ones((20, 2)), np.arange(20) % 2)


@pytest.mark.parametrize("bad", [None, np.nan, np.inf, 0.2])
def test_missing_or_fractional_levels_are_not_treated_as_unknown(bad):
    X = [["a"], ["b"]] * 10
    y = np.arange(20) % 2
    estimator = OrdinalClassifier(categorical_features={0: 2}, epochs=1).fit(X, y)
    with pytest.raises(ValueError, match="Categorical column 0"):
        estimator.predict_proba([[bad]])


def test_numeric_only_gates_keep_column_order_after_reload(tmp_path):
    pd = pytest.importorskip("pandas")
    X = pd.DataFrame({"price": range(20), "distance": np.arange(20) ** 2})
    y = np.arange(len(X)) % 2
    options = {"classes": [0, 1], "feature_gates": ["price"], "epochs": 1}
    with pytest.raises(ValueError, match="feature names"):
        fit(X, y, X.iloc[:, ::-1], y, **options)
    predictor = fit(X, y, X, y, **options).predictor
    save(predictor, tmp_path / "gated.pt")
    restored = load(tmp_path / "gated.pt")
    np.testing.assert_array_equal(restored.predict_proba(X), predictor.predict_proba(X))
    with pytest.raises(ValueError, match="feature names"):
        restored.predict_proba(X.iloc[:, ::-1])
