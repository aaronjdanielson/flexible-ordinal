"""Predictor methods: batching and expected values."""

import numpy as np
import pytest

from flexible_ordinal import fit


@pytest.fixture(scope="module")
def ratings():
    """A fitted model on a 1-5 integer rating scale."""
    rng = np.random.default_rng(8)
    X = rng.normal(size=(250, 3))
    y = 1 + np.digitize(X[:, 0] + rng.logistic(size=250), [-1.5, -0.5, 0.5, 1.5])
    result = fit(X[:200], y[:200], X[200:], y[200:], classes=(1, 2, 3, 4, 5), epochs=5)
    return result.predictor, X[200:]


def test_every_prediction_method_gives_the_same_answer_in_any_batch_size(ratings):
    predictor, X = ratings
    # The proportional-odds head computes in float32, so batch shapes can move the
    # last bits of a probability; anything coarser would be a batching bug.
    close = {"rtol": 1e-6, "atol": 1e-9}
    np.testing.assert_allclose(
        predictor.predict_proba(X, batch_size=7), predictor.predict_proba(X), **close
    )
    np.testing.assert_allclose(
        predictor.predict_cdf(X, batch_size=7), predictor.predict_cdf(X), **close
    )
    np.testing.assert_array_equal(predictor.predict(X, batch_size=7), predictor.predict(X))
    np.testing.assert_allclose(
        predictor.predict_expected(X, batch_size=7), predictor.predict_expected(X), **close
    )
    np.testing.assert_array_equal(
        predictor.sample(X, 3, seed=0, batch_size=7), predictor.sample(X, 3, seed=0)
    )


def test_expected_value_uses_integer_labels_by_default(ratings):
    predictor, X = ratings
    expected = predictor.predict_expected(X)
    np.testing.assert_allclose(expected, predictor.predict_proba(X) @ np.arange(1.0, 6.0))
    assert expected.shape == (len(X),)
    assert ((expected >= 1) & (expected <= 5)).all()


def test_expected_value_accepts_explicit_scores(ratings):
    predictor, X = ratings
    scores = [0.0, 10.0, 20.0, 30.0, 100.0]
    np.testing.assert_allclose(
        predictor.predict_expected(X, scores), predictor.predict_proba(X) @ np.asarray(scores)
    )


@pytest.mark.parametrize("scores", [[1.0, 2.0], [1.0, 2.0, np.nan, 4.0, 5.0], [[1, 2, 3, 4, 5]]])
def test_expected_value_rejects_malformed_scores(ratings, scores):
    predictor, X = ratings
    with pytest.raises(ValueError, match="5 finite numbers"):
        predictor.predict_expected(X, scores)


def test_string_labels_need_explicit_scores():
    rng = np.random.default_rng(1)
    X = rng.normal(size=(90, 2))
    y = np.asarray(["low", "mid", "high"])[np.digitize(X[:, 0], [-0.4, 0.4])]
    predictor = fit(
        X[:60], y[:60], X[60:], y[60:], classes=("low", "mid", "high"), epochs=2
    ).predictor
    with pytest.raises(ValueError, match="pass scores"):
        predictor.predict_expected(X)
    assert predictor.predict_expected(X, scores=[0, 1, 2]).shape == (90,)


def test_an_invalid_rule_is_rejected_before_predicting(ratings):
    predictor, X = ratings
    with pytest.raises(ValueError, match="rule must be"):
        predictor.predict(X, rule="mean")
