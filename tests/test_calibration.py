"""Scoring saved predictions, and per-boundary / class-wise calibration."""

import numpy as np
import pytest

from flexible_ordinal import evaluate as evaluate_predictor
from flexible_ordinal import fit
from flexible_ordinal.evaluate import (
    StoredPredictions,
    calibration,
    score_predictions,
)


def test_score_predictions_matches_scoring_the_live_predictor():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 3))
    y = np.asarray(["a", "b", "c"])[rng.integers(0, 3, 200)]
    result = fit(
        X[:140],
        y[:140],
        X[140:],
        y[140:],
        classes=["a", "b", "c"],
        hidden_dims=(4,),
        epochs=5,
        patience=5,
        seed=0,
    )
    live = evaluate_predictor(result.predictor, X, y)
    stored = score_predictions(result.predictor.predict_log_proba(X), y, ("a", "b", "c"))
    assert live == stored


def test_stored_predictions_rejects_unnormalized_input():
    bad = np.log(np.array([[0.5, 0.5, 0.5]]))  # sums to 1.5
    with pytest.raises(FloatingPointError, match="sum to"):
        StoredPredictions(bad, (1, 2, 3))


def test_stored_predictions_rejects_a_column_count_mismatch():
    log_p = np.log(np.array([[0.5, 0.5]]))
    with pytest.raises(ValueError, match="columns must match"):
        StoredPredictions(log_p, (1, 2, 3))


def test_calibration_matches_a_hand_computation():
    # K=3, 4 rows, 2 bins. CDF columns are P(Y<=1) and P(Y<=2).
    p = np.array([[0.7, 0.2, 0.1], [0.6, 0.3, 0.1], [0.1, 0.2, 0.7], [0.2, 0.2, 0.6]])
    y = np.array([1, 1, 3, 3])
    out = calibration(np.log(p), y, (1, 2, 3), n_bins=2)

    cdf = np.cumsum(p, axis=1)[:, :-1]
    ranks = np.array([0, 0, 2, 2])
    gaps = []
    for k in range(2):
        column, target = cdf[:, k], (ranks <= k).astype(float)
        index = np.clip((column * 2).astype(int), 0, 1)
        gap = sum(
            (index == b).sum() * abs(column[index == b].mean() - target[index == b].mean())
            for b in (0, 1)
            if (index == b).any()
        )
        gaps.append(gap / 4)
    assert out["cumulative_ece"] == pytest.approx(float(np.mean(gaps)))


def test_every_row_lands_in_exactly_one_bin_per_boundary():
    rng = np.random.default_rng(1)
    n, K = 300, 5
    p = rng.dirichlet([2] * K, size=n)
    y = rng.integers(1, K + 1, n)
    out = calibration(np.log(p), y, tuple(range(1, K + 1)))
    for kind, count in (("cumulative", K - 1), ("classwise", K)):
        for boundary in range(count):
            rows = [r for r in out["rows"] if r["kind"] == kind and r["boundary"] == boundary]
            assert sum(r["count"] for r in rows) == n
            assert all(r["count"] > 0 for r in rows), "empty bins must be omitted"


def test_calibration_separates_a_calibrated_from_a_miscalibrated_predictor():
    rng = np.random.default_rng(2)
    n, K = 20000, 5
    p = rng.dirichlet([2] * K, size=n)
    y = np.array([rng.choice(K, p=row) for row in p]) + 1
    good = calibration(np.log(p), y, tuple(range(1, K + 1)))
    # Shift mass toward the first class to break calibration.
    skewed = p * np.array([4.0, 1, 1, 1, 1])
    skewed = skewed / skewed.sum(axis=1, keepdims=True)
    bad = calibration(np.log(skewed), y, tuple(range(1, K + 1)))
    assert good["cumulative_ece"] < 0.02
    assert bad["cumulative_ece"] > 5 * good["cumulative_ece"]


def test_classwise_calibration_is_a_distinct_signal():
    """Cumulative calibration can look fine while a rare class is mispredicted."""
    rng = np.random.default_rng(3)
    n, K = 4000, 4
    p = rng.dirichlet([6, 6, 6, 0.4], size=n)
    y = np.array([rng.choice(K, p=row) for row in p]) + 1
    out = calibration(np.log(p), y, tuple(range(1, K + 1)))
    assert out["classwise_ece"] != out["cumulative_ece"]
    assert 0.0 <= out["classwise_ece"] < 1.0


def test_small_samples_have_a_calibration_floor():
    """A perfect predictor still scores well above zero at benchmark sizes.

    This is why the scalar must not be compared across datasets of different n.
    """
    rng = np.random.default_rng(4)
    scores = {}
    for n in (100, 20000):
        p = rng.dirichlet([2] * 5, size=n)
        y = np.array([rng.choice(5, p=row) for row in p]) + 1
        scores[n] = calibration(np.log(p), y, (1, 2, 3, 4, 5))["cumulative_ece"]
    assert scores[100] > 4 * scores[20000] > 0
