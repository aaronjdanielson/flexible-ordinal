"""Checkpoint round trips for label types that NumPy produces implicitly."""

import numpy as np
import pytest
import torch

from flexible_ordinal import fit, load, save
from flexible_ordinal.io import FORMAT_VERSION


def _tiny_fit(y, classes, **options):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(len(y), 3))
    return fit(
        X[:80], y[:80], X[80:], y[80:], classes=classes, hidden_dims=(4,), epochs=2, seed=0,
        **options,
    ), X  # fmt: skip


@pytest.mark.parametrize(
    "y",
    [
        np.random.default_rng(1).integers(0, 3, 120),  # np.int64
        np.asarray(["lo", "mid", "hi"])[np.random.default_rng(1).integers(0, 3, 120)],
    ],
    ids=["numpy-int", "numpy-str"],
)
def test_classes_built_from_numpy_values_survive_save_and_load(y, tmp_path):
    # sorted(set(array)) yields NumPy scalars; weights_only loading rejects those.
    classes = sorted(set(y))
    assert isinstance(classes[0], np.generic)
    result, X = _tiny_fit(y, classes)
    path = tmp_path / "model.pt"
    save(result.predictor, path)
    restored = load(path)
    assert all(not isinstance(label, np.generic) for label in restored.classes)
    assert restored.classes == result.predictor.classes
    np.testing.assert_array_equal(
        restored.predict_log_proba(X),
        result.predictor.predict_log_proba(X),
    )


def test_an_unknown_checkpoint_format_is_rejected(tmp_path):
    result, _ = _tiny_fit(np.tile([0, 1, 2], 40), [0, 1, 2])
    path = tmp_path / "model.pt"
    save(result.predictor, path)
    checkpoint = torch.load(path, weights_only=True)
    checkpoint["format_version"] = FORMAT_VERSION + 1
    torch.save(checkpoint, path)
    with pytest.raises(ValueError, match="Unsupported checkpoint format"):
        load(path)


def test_numpy_architecture_arguments_round_trip(tmp_path):
    """NumPy sizes and names are stored as plain Python values, so weights-only loading works."""
    rng = np.random.default_rng(2)
    X = rng.normal(size=(60, 3))
    y = rng.integers(0, 3, size=60)
    result = fit(
        X, y, X, y, classes=np.arange(3), hidden_dims=np.array([4, 3]), head=np.str_("softmax"),
        epochs=2,
    )  # fmt: skip
    model = result.predictor.model
    assert model.hidden_dims == (4, 3) and all(type(width) is int for width in model.hidden_dims)
    assert type(model.head_name) is str
    save(result.predictor, tmp_path / "numpy.pt")
    restored = load(tmp_path / "numpy.pt")
    np.testing.assert_array_equal(restored.predict_proba(X), result.predictor.predict_proba(X))


def test_fractional_sizes_are_rejected():
    from flexible_ordinal import OrdinalModel

    with pytest.raises(ValueError, match="hidden_dims must be an integer >= 1"):
        OrdinalModel(3, 4, hidden_dims=(8.5,))


def test_save_refuses_a_model_it_could_not_rebuild(tmp_path):
    """A replaced feature network would otherwise reload as the built-in one."""
    from torch import nn

    rng = np.random.default_rng(3)
    X = rng.normal(size=(60, 3))
    y = rng.integers(0, 3, size=60)
    predictor = fit(X, y, X, y, classes=(0, 1, 2), hidden_dims=(4,), epochs=2).predictor
    save(predictor, tmp_path / "standard.pt")  # the built-in architecture saves
    # Same weight shapes, different activation: load would silently restore SiLU.
    predictor.model.feature_net = nn.Sequential(nn.Linear(3, 4), nn.ReLU())
    with pytest.raises(ValueError, match="would reload as a different network"):
        save(predictor, tmp_path / "custom.pt")
    assert not (tmp_path / "custom.pt").exists()


def test_format_2_loads_as_the_original_silu_architecture(tmp_path):
    result, X = _tiny_fit(np.tile([0, 1, 2], 40), [0, 1, 2])
    path = tmp_path / "format2.pt"
    save(result.predictor, path)
    checkpoint = torch.load(path, weights_only=True)
    checkpoint["format_version"] = 2
    for key in ("mlp", "categories", "custom_layout", "posterior"):
        del checkpoint[key]
    torch.save(checkpoint, path)
    restored = load(path)
    assert restored.categories is None and restored.posterior is None
    np.testing.assert_array_equal(restored.predict_proba(X), result.predictor.predict_proba(X))


def test_save_rejects_unrecorded_activation_changes(tmp_path):
    result, _ = _tiny_fit(np.tile([0, 1, 2], 40), [0, 1, 2])
    result.predictor.model.feature_net[1] = torch.nn.ReLU()
    with pytest.raises(ValueError, match="would reload as a different network"):
        save(result.predictor, tmp_path / "modified.pt")


def test_save_rejects_changed_layer_settings(tmp_path):
    """Settings that leave every tensor shape alone, such as a dropout rate, count too."""
    result, _ = _tiny_fit(np.tile([0, 1, 2], 40), [0, 1, 2], dropout=0.1)
    result.predictor.model.feature_net[2].p = 0.5
    with pytest.raises(ValueError, match="would reload as a different network"):
        save(result.predictor, tmp_path / "modified.pt")
