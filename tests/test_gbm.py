"""Gradient-boosting comparison helpers (optional scikit-learn extra)."""

import numpy as np
import pytest

pytest.importorskip("sklearn")

from flexible_ordinal import evaluate
from flexible_ordinal.gbm import STAGE, fit_multiclass_gbm, fit_ordinal_gbm


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 3))
    latent = 1.5 * X[:, 0] - X[:, 1] + rng.logistic(size=len(X))
    y = np.digitize(latent, [-1.0, 1.0])
    return X[:150], y[:150], X[150:225], y[150:225], X[225:], y[225:]


@pytest.mark.parametrize("builder", [fit_multiclass_gbm, fit_ordinal_gbm])
def test_predictions_for_new_rows_match_the_stored_test_predictions(builder, data):
    X_tr, y_tr, X_va, y_va, X_te, _ = data
    gbm = builder(X_tr, y_tr, X_va, y_va, X_te, classes=(0, 1, 2), max_iter=50)
    np.testing.assert_allclose(gbm.predict_log_proba(X_te), gbm.predict_log_proba())
    # Regression: X used to be ignored, silently scoring the stored rows instead.
    other = gbm.predict_log_proba(X_va)
    assert other.shape == (len(X_va), 3)
    assert not np.allclose(other[: len(X_te)], gbm.predict_log_proba()[: len(X_va)])
    np.testing.assert_allclose(np.exp(other).sum(axis=1), 1.0)
    assert np.isfinite(evaluate(gbm, X_va, y_va)["rps"])


@pytest.mark.parametrize("builder", [fit_multiclass_gbm, fit_ordinal_gbm])
def test_x_test_is_optional(builder, data):
    X_tr, y_tr, X_va, y_va, X_te, _ = data
    gbm = builder(X_tr, y_tr, X_va, y_va, classes=(0, 1, 2), max_iter=25)
    assert gbm.log_proba is None
    with pytest.raises(ValueError, match="No X_test"):
        gbm.predict_log_proba()
    assert gbm.predict_proba(X_te).shape == (len(X_te), 3)


def test_multiclass_gbm_is_exactly_invariant_to_the_declared_order(data):
    # The order-permutation control relies on an exact zero penalty for this model.
    X_tr, y_tr, X_va, y_va, X_te, _ = data
    natural = fit_multiclass_gbm(X_tr, y_tr, X_va, y_va, X_te, classes=(0, 1, 2), max_iter=50)
    permuted = fit_multiclass_gbm(X_tr, y_tr, X_va, y_va, X_te, classes=(2, 0, 1), max_iter=50)
    restore = [permuted.classes.index(label) for label in natural.classes]
    np.testing.assert_array_equal(permuted.predict_log_proba()[:, restore], natural.log_proba)


@pytest.mark.parametrize("max_iter", [10, 60])
def test_max_iter_is_respected_exactly(max_iter, data):
    X_tr, y_tr, X_va, y_va, _, _ = data
    gbm = fit_multiclass_gbm(
        X_tr, y_tr, X_va, y_va, classes=(0, 1, 2), max_iter=max_iter, patience=100
    )
    assert gbm.history[-1]["iterations"] == max_iter
    assert gbm.best_iterations <= max_iter


@pytest.mark.parametrize("labels", [(2, 5), ("no", "yes")])
def test_two_category_multiclass_selects_on_the_label_likelihood(labels, data):
    # Regression: binary problems used raw labels as 0/1 outcomes, which raised
    # for strings and gave a meaningless early-stopping loss for labels like (2, 5).
    X_tr, y_tr, X_va, y_va, _, _ = data
    names = np.asarray(labels, dtype=object)
    valid = names[(y_va > 0).astype(int)]
    gbm = fit_multiclass_gbm(
        X_tr, names[(y_tr > 0).astype(int)], X_va, valid, classes=labels, max_iter=50, patience=100
    )
    recorded = {row["iterations"]: row["valid_loss"] for row in gbm.history}
    log_p = gbm.predict_log_proba(X_va)
    ranks = np.asarray([labels.index(label) for label in valid])
    nll = -log_p[np.arange(len(ranks)), ranks].mean()
    assert recorded[gbm.best_iterations] == pytest.approx(nll, rel=1e-9)


def test_frank_hall_history_has_one_entry_per_threshold(data):
    X_tr, y_tr, X_va, y_va, X_te, _ = data
    gbm = fit_ordinal_gbm(X_tr, y_tr, X_va, y_va, X_te, classes=(0, 1, 2, 3), max_iter=25)
    assert len(gbm.history) == 3
    assert gbm.history[-1] == []  # no training row has category 3
    assert np.isneginf(gbm.predict_log_proba()[:, 3]).all()


def test_label_errors_are_explained(data):
    X_tr, y_tr, X_va, y_va, _, _ = data
    with pytest.raises(ValueError, match="missing from y_train"):
        fit_multiclass_gbm(X_tr, y_tr, X_va, y_va, classes=(0, 1, 2, 3), max_iter=25)
    with pytest.raises(ValueError, match="y_valid contains 7"):
        fit_ordinal_gbm(
            X_tr, y_tr, X_va, np.where(y_va == 0, 7, y_va), classes=(0, 1, 2), max_iter=25
        )


@pytest.mark.parametrize("floor", [-0.1, 1.0])
def test_floor_must_be_a_probability_below_one(floor, data):
    X_tr, y_tr, X_va, y_va, _, _ = data
    with pytest.raises(ValueError, match="floor"):
        fit_ordinal_gbm(X_tr, y_tr, X_va, y_va, classes=(0, 1, 2), floor=floor)


# --- search bookkeeping ------------------------------------------------------


def test_search_length_is_recorded_separately_from_the_selected_size(data):
    # Regression: the runner reported the selected size as the number of stages
    # evaluated. A patience stop evaluates `patience` stages past the best one.
    X_tr, y_tr, X_va, y_va, _, _ = data
    gbm = fit_multiclass_gbm(X_tr, y_tr, X_va, y_va, classes=(0, 1, 2), max_iter=500, patience=2)
    assert gbm.stop_reason == "patience"
    assert gbm.stages_run == gbm.history[-1]["iterations"] < 500
    assert gbm.stages_run == gbm.best_iterations + 2 * STAGE


def test_a_search_that_reaches_max_iter_says_so(data):
    X_tr, y_tr, X_va, y_va, _, _ = data
    gbm = fit_multiclass_gbm(X_tr, y_tr, X_va, y_va, classes=(0, 1, 2), max_iter=60, patience=100)
    assert (gbm.stop_reason, gbm.stages_run) == ("max_iter", 60)
    assert gbm.best_iterations <= 60
    assert gbm.thresholds == []


def test_frank_hall_records_each_threshold_search(data):
    X_tr, y_tr, X_va, y_va, _, _ = data
    gbm = fit_ordinal_gbm(X_tr, y_tr, X_va, y_va, classes=(0, 1, 2, 3), max_iter=500, patience=1)
    fitted, constant = gbm.thresholds[:2], gbm.thresholds[2]
    assert [t["above"] for t in gbm.thresholds] == [0, 1, 2]
    for search, history in zip(fitted, gbm.history[:2], strict=True):
        assert search["stop_reason"] == "patience"
        assert search["stages_run"] == history[-1]["iterations"]
        assert search["stages_run"] == search["best_iterations"] + STAGE
    # No training row has category 3, so the last threshold needs no model.
    assert constant == {
        "above": 2,
        "best_iterations": 0,
        "stages_run": 0,
        "stop_reason": "constant",
    }
    assert gbm.best_iterations == max(t["best_iterations"] for t in gbm.thresholds)
    assert gbm.stages_run == max(t["stages_run"] for t in gbm.thresholds)
    assert gbm.stop_reason == "patience"


def test_frank_hall_is_budget_limited_if_any_threshold_reaches_max_iter(data):
    X_tr, y_tr, X_va, y_va, _, _ = data
    gbm = fit_ordinal_gbm(X_tr, y_tr, X_va, y_va, classes=(0, 1, 2), max_iter=50, patience=100)
    assert {t["stop_reason"] for t in gbm.thresholds} == {"max_iter"}
    assert (gbm.stop_reason, gbm.stages_run) == ("max_iter", 50)
