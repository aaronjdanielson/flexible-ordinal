"""Public API contracts: exports, stopping metadata, and input-error messages."""

import numpy as np
import pytest

import flexible_ordinal
from flexible_ordinal import HEADS, LOSSES, calibration, fit


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(150, 3))
    y = np.asarray(["low", "mid", "high"])[np.digitize(X[:, 0], [-0.4, 0.4])]
    return X, y, ("low", "mid", "high")


def test_top_level_exports_are_importable():
    for name in flexible_ordinal.__all__:
        assert hasattr(flexible_ordinal, name), name
    assert isinstance(flexible_ordinal.__version__, str)


def test_registries_are_read_only():
    with pytest.raises(TypeError):
        HEADS["softmax"] = None
    with pytest.raises(TypeError):
        LOSSES["nll"] = None


def test_stop_reason_reports_early_stopping(data):
    X, y, classes = data
    result = fit(
        X[:100],
        y[:100],
        X[100:],
        y[100:],
        classes=classes,
        hidden_dims=(),
        epochs=500,
        patience=1,
        min_delta=10.0,
        seed=0,
    )
    assert result.stop_reason == "patience"
    assert result.epochs_run == len(result.history) < 500


def test_stop_reason_reports_an_exhausted_budget(data):
    X, y, classes = data
    result = fit(
        X[:100],
        y[:100],
        X[100:],
        y[100:],
        classes=classes,
        hidden_dims=(),
        epochs=3,
        patience=100,
        seed=0,
    )
    assert result.stop_reason == "max_epochs"
    assert result.epochs_run == 3


def test_unsupported_head_options_raise_a_clear_error(data):
    X, y, classes = data
    with pytest.raises(ValueError, match="Invalid head_options for the 'softmax' head"):
        fit(
            X[:100],
            y[:100],
            X[100:],
            y[100:],
            classes=classes,
            head="softmax",
            head_options={"temperature": 2.0},
            epochs=1,
        )


def test_errors_name_the_offending_input_and_labels(data):
    X, y, classes = data
    y_valid = y[100:].astype(object)  # a fixed-width str array would truncate
    y_valid[0] = "extreme"
    with pytest.raises(ValueError, match="y_valid contains 'extreme'"):
        fit(X[:100], y[:100], X[100:], y_valid, classes=classes, epochs=1)
    with pytest.raises(ValueError, match="X_valid"):
        fit(X[:100], y[:100], X[100:, :2], y[100:], classes=classes, epochs=1)
    train = y[:100] != "high"
    with pytest.raises(ValueError, match=r"missing from y_train: \['high'\]"):
        fit(X[:100][train], y[:100][train], X[100:], y[100:], classes=classes, epochs=1)


@pytest.mark.parametrize("n_bins", [0, -1, 2.5, True])
def test_calibration_rejects_invalid_bin_counts(n_bins):
    log_p = np.log(np.full((4, 2), 0.5))
    with pytest.raises(ValueError, match="n_bins"):
        calibration(log_p, [0, 1, 0, 1], classes=(0, 1), n_bins=n_bins)
