"""Regressions for precision, label validation, dtype persistence, and normalization."""

import numpy as np
import pytest
import torch

from flexible_ordinal import OrdinalModel, Predictor, fit, load, save
from flexible_ordinal.data import class_order, features
from flexible_ordinal.heads import assert_normalized, ordered_log_probs


# --- 1. Large-offset predictors keep their distinctions -----------------------

def test_large_offset_features_are_not_collapsed_by_conversion():
    """1700000001 and 1700000002 share one float32 value; conversion must not round."""
    raw = np.array([[1700000000], [1700000001], [1700000002]], dtype=np.int64)
    tensor = features(raw)
    assert tensor.dtype == torch.float64
    assert len(torch.unique(tensor)) == 3
    np.testing.assert_array_equal(tensor.numpy().ravel(), raw.ravel().astype(np.float64))


def test_standardization_preserves_large_offset_distinctions():
    """Centering happens before the cast, so the standardized rows stay distinct."""
    raw = np.array([[1700000000], [1700000001], [1700000002]], dtype=np.int64)
    X = features(raw)
    model = OrdinalModel(1, 3, hidden_dims=())
    with torch.no_grad():
        model.feature_mean.copy_(X.mean(0))
        model.feature_scale.copy_(X.std(0, unbiased=False))
    standardized = (
        X.to(torch.float64) - model.feature_mean
    ) / model.feature_scale
    assert len(torch.unique(standardized)) == 3
    # offsets 0,1,2 have mean 1 and population sd sqrt(2/3).
    expected = torch.tensor([-1.0, 0.0, 1.0], dtype=torch.float64) / (2 / 3) ** 0.5
    torch.testing.assert_close(standardized.ravel(), expected)


def test_timestamp_like_features_train_and_separate_classes():
    offsets = np.arange(300, dtype=np.int64)
    X = (1_700_000_000 + offsets).reshape(-1, 1)
    y = np.where(offsets < 100, "low", np.where(offsets < 200, "middle", "high"))
    result = fit(
        X[::2], y[::2], X[1::2], y[1::2], classes=["low", "middle", "high"],
        hidden_dims=(8,), epochs=400, patience=400, learning_rate=1e-2, seed=0,
    )
    # A collapsed feature would make every row identical, capping accuracy at the
    # 1/3 majority rate and leaving a single predicted class.
    predicted = result.predictor.predict(X)
    assert set(predicted.tolist()) == {"low", "middle", "high"}
    assert (predicted == y).mean() > 0.9


# --- 2. Label validation by value, not NumPy dtype ---------------------------

@pytest.mark.parametrize("classes", [
    np.array(["low", "middle", "high"], dtype=object),
    np.array(["low", "middle", "high"]),
    ["low", "middle", "high"],
    np.array([1, 2, 3], dtype=object),
    np.array([1, 2, 3], dtype=np.int64),
    [1, 2, 3],
])
def test_valid_label_sequences_are_accepted_whatever_the_container(classes):
    assert class_order(classes) == tuple(np.asarray(classes, dtype=object).tolist())


def test_object_array_labels_work_end_to_end():
    classes = np.array(["low", "middle", "high"], dtype=object)
    rng = np.random.default_rng(3)
    X = rng.normal(size=(90, 2))
    y = np.asarray(classes, dtype=object)[rng.integers(0, 3, 90)]
    result = fit(X[:60], y[:60], X[60:], y[60:], classes=classes,
                 hidden_dims=(4,), epochs=3, patience=3, seed=0)
    assert result.predictor.classes == ("low", "middle", "high")


@pytest.mark.parametrize("classes", [
    ["low", 2, "high"],                      # mixed types
    [True, False],                           # booleans are not integer labels
    ["only_one"],                            # fewer than two
    ["a", "a", "b"],                         # not unique
    [[1, 2], [3, 4]],                        # not one-dimensional
])
def test_invalid_label_sequences_are_still_rejected(classes):
    with pytest.raises(ValueError):
        class_order(classes)


# --- 3. Checkpoints preserve the parameter dtype -----------------------------

@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_checkpoint_round_trips_parameter_dtype_under_any_default(dtype, tmp_path):
    model = OrdinalModel(2, 3, hidden_dims=(4,), dtype=dtype)
    predictor = Predictor(model, ("a", "b", "c"))
    X = np.random.default_rng(0).normal(size=(5, 2))
    before = predictor.predict_log_proba(X)
    path = tmp_path / f"{dtype}.pt"
    save(predictor, path)

    previous = torch.get_default_dtype()
    try:                                     # load under the *other* default
        torch.set_default_dtype(
            torch.float64 if dtype is torch.float32 else torch.float32
        )
        restored = load(path)
    finally:
        torch.set_default_dtype(previous)

    assert restored.model.parameter_dtype == dtype
    np.testing.assert_array_equal(restored.predict_log_proba(X), before)


def test_scaling_buffers_stay_float64_regardless_of_parameter_dtype():
    model = OrdinalModel(2, 3, hidden_dims=(4,), dtype=torch.float32)
    assert model.parameter_dtype == torch.float32
    assert model.feature_mean.dtype == torch.float64
    assert model.feature_scale.dtype == torch.float64


def test_unknown_checkpoint_dtype_is_rejected(tmp_path):
    model = OrdinalModel(2, 3, hidden_dims=(4,))
    save(Predictor(model, ("a", "b", "c")), tmp_path / "m.pt")
    checkpoint = torch.load(tmp_path / "m.pt", weights_only=True)
    checkpoint["dtype"] = "torch.int64"
    torch.save(checkpoint, tmp_path / "bad.pt")
    with pytest.raises(ValueError, match="Unsupported checkpoint dtype"):
        load(tmp_path / "bad.pt")


# --- 4. Normalization survives extreme cutpoints, or is reported -------------

def test_extreme_cutpoints_still_yield_a_normalized_distribution():
    """float32 gave [0, 0.5, 0.125, 0.5] summing to 1.125; float64 must not."""
    log_p = ordered_log_probs(torch.tensor([1e8]), torch.tensor([1e8, 0.0]))
    total = float(log_p.exp().sum())
    assert total == pytest.approx(1.0, abs=1e-6), log_p.exp()


def test_unrepresentable_cutpoints_raise_instead_of_renormalizing():
    """Beyond float64's reach the identity fails; that must be reported, not hidden."""
    with pytest.raises(FloatingPointError, match="sum to"):
        ordered_log_probs(torch.tensor([1e300]), torch.tensor([1e300, 0.0]))


def test_assert_normalized_accepts_a_proper_distribution():
    log_p = torch.log(torch.tensor([[0.2, 0.3, 0.5]], dtype=torch.float64))
    assert_normalized(log_p)


def test_predictor_reports_unnormalized_output():
    model = OrdinalModel(1, 4, hidden_dims=(), dtype=torch.float64)
    with torch.no_grad():
        model.head.score.weight.zero_()
        model.head.score.bias.fill_(1e300)
        model.head.raw_gaps.copy_(torch.tensor([1e300, 0.0]))
    predictor = Predictor(model, ("a", "b", "c", "d"))
    with pytest.raises(FloatingPointError):
        predictor.predict_log_proba([[0.0]])


# --- Phase 1: interoperability and reporting fixes ---------------------------

def test_checkpoint_without_a_dtype_key_loads_as_float32(tmp_path):
    """A format-2 file written before the dtype key must still load."""
    model = OrdinalModel(2, 3, hidden_dims=(4,))
    save(Predictor(model, ("a", "b", "c")), tmp_path / "m.pt")
    checkpoint = torch.load(tmp_path / "m.pt", weights_only=True)
    del checkpoint["dtype"]                      # as an external writer would leave it
    torch.save(checkpoint, tmp_path / "nodtype.pt")
    restored = load(tmp_path / "nodtype.pt")
    assert restored.model.parameter_dtype == torch.float32
    X = np.random.default_rng(0).normal(size=(4, 2))
    np.testing.assert_array_equal(
        restored.predict_log_proba(X), load(tmp_path / "m.pt").predict_log_proba(X),
    )


def test_reported_cutpoints_stay_distinct_where_float32_would_tie():
    """softplus underflows to 0 below about -104 in float32; float64 does not."""
    model = OrdinalModel(1, 4, hidden_dims=())
    with torch.no_grad():
        model.head.raw_gaps.copy_(torch.tensor([-200.0, 5.0]))
    reported = model.cutpoints
    assert reported.dtype == torch.float64
    assert (reported.diff() > 0).all(), reported
    # float32 would have collapsed the first gap to exactly zero.
    assert float(torch.nn.functional.softplus(torch.tensor([-200.0]))[0]) == 0.0


def test_standardize_false_leaves_identity_scaling_buffers():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 3)) * 50 + 100
    y = np.asarray(["a", "b", "c"])[rng.integers(0, 3, 80)]
    kwargs = dict(classes=["a", "b", "c"], hidden_dims=(4,), epochs=2,
                  patience=2, seed=0)
    scaled = fit(X[:60], y[:60], X[60:], y[60:], **kwargs)
    identity = fit(X[:60], y[:60], X[60:], y[60:], standardize=False, **kwargs)
    assert not torch.allclose(scaled.predictor.model.feature_mean,
                              torch.zeros(3, dtype=torch.float64))
    torch.testing.assert_close(identity.predictor.model.feature_mean,
                               torch.zeros(3, dtype=torch.float64))
    torch.testing.assert_close(identity.predictor.model.feature_scale,
                               torch.ones(3, dtype=torch.float64))


def test_standardize_defaults_to_the_previous_behaviour():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(60, 2))
    y = np.asarray([1, 2, 3])[rng.integers(0, 3, 60)]
    kwargs = dict(classes=[1, 2, 3], hidden_dims=(4,), epochs=3, patience=3, seed=0)
    default = fit(X[:40], y[:40], X[40:], y[40:], **kwargs)
    explicit = fit(X[:40], y[:40], X[40:], y[40:], standardize=True, **kwargs)
    np.testing.assert_array_equal(
        default.predictor.predict_log_proba(X), explicit.predictor.predict_log_proba(X),
    )
