"""Checkpoint round trips for label types that NumPy produces implicitly."""

import numpy as np
import pytest
import torch

from flexible_ordinal import fit, load, save
from flexible_ordinal.io import FORMAT_VERSION


def _tiny_fit(y, classes):
    rng = np.random.default_rng(0)
    X = rng.normal(size=(len(y), 3))
    return fit(
        X[:80], y[:80], X[80:], y[80:], classes=classes, hidden_dims=(4,), epochs=2, seed=0
    ), X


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
