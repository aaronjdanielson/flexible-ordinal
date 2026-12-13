"""Choosing a head by validation NLL with select_head."""

import numpy as np
import pytest

from flexible_ordinal import HEADS, fit, select_head

CLASSES = ("low", "mid", "high")
OPTIONS = {"classes": CLASSES, "hidden_dims": (4,), "epochs": 6, "seed": 1}


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(240, 3))
    latent = X[:, 0] + rng.logistic(size=240)
    y = np.asarray(CLASSES)[np.digitize(latent, [-0.8, 0.8])]
    return X[:160], y[:160], X[160:], y[160:]


def test_the_lowest_validation_nll_wins(data):
    heads = ("proportional_odds", "softmax", "log_concave")
    selection = select_head(*data, heads=heads, **OPTIONS)
    assert tuple(selection.scores) == heads
    assert selection.head == min(selection.scores, key=selection.scores.__getitem__)
    assert selection.best is selection.results[selection.head]
    assert selection.predictor is selection.best.predictor
    for name, result in selection.results.items():
        assert result.head == name
        assert selection.scores[name] == min(row["valid_nll"] for row in result.history)


def test_each_candidate_is_the_fit_of_that_head(data):
    selection = select_head(*data, heads=("adjacent", "continuation"), **OPTIONS)
    alone = fit(*data, head="continuation", **OPTIONS)
    X_valid = data[2]
    np.testing.assert_array_equal(
        selection.results["continuation"].predictor.predict_proba(X_valid),
        alone.predictor.predict_proba(X_valid),
    )


def test_every_head_is_a_candidate_by_default(data):
    selection = select_head(*data, **{**OPTIONS, "epochs": 2})
    assert tuple(selection.scores) == tuple(HEADS)


@pytest.mark.parametrize(
    ("kwargs", "error", "message"),
    [
        ({"heads": ("proportional_odds", "probit")}, ValueError, "Unknown heads \\['probit'\\]"),
        ({"heads": ()}, ValueError, "at least one head"),
        ({"heads": ("softmax", "softmax")}, ValueError, "repeat"),
        ({"heads": "softmax"}, TypeError, "not a single string"),
        ({"head": "softmax"}, TypeError, "heads="),
    ],
)
def test_invalid_candidates_are_rejected(data, kwargs, error, message):
    with pytest.raises(error, match=message):
        select_head(*data, **{**OPTIONS, **kwargs})
