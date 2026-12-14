"""OrdinalClassifier: the scikit-learn-style estimator."""

import pickle
import warnings

import numpy as np
import pytest

from flexible_ordinal import (
    HEADS,
    OrdinalClassifier,
    calibration,
    evaluate,
    fit,
    ordinal_scorer,
    score_predictions,
)
from flexible_ordinal.datasets import stratified_split
from flexible_ordinal.estimator import ConvergenceWarning, NotFittedError

CLASSES = ("low", "mid", "high")
FAST = {"hidden_dims": (8,), "epochs": 15, "patience": 5}


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(21)
    X = rng.normal(size=(300, 4))
    latent = 1.2 * X[:, 0] - 0.8 * X[:, 1] + rng.logistic(size=300)
    ranks = np.digitize(latent, [-0.8, 0.8])
    return X, np.asarray(CLASSES)[ranks], ranks + 1  # string and integer labels


@pytest.fixture(scope="module")
def fitted(data):
    X, y, _ = data
    return OrdinalClassifier(classes=CLASSES, **FAST).fit(X, y)


# -- fitting -------------------------------------------------------------------


def test_fit_returns_the_estimator_with_fitted_attributes(data):
    X, y, _ = data
    model = OrdinalClassifier(classes=CLASSES, **FAST)
    assert model.fit(X, y) is model
    np.testing.assert_array_equal(model.classes_, CLASSES)
    assert model.n_features_in_ == 4
    assert not hasattr(model, "feature_names_in_")
    assert model.head_ == "proportional_odds"
    assert list(model.head_scores_) == ["proportional_odds"]
    assert model.n_iter_ == len(model.history_) >= model.best_epoch_
    assert model.stop_reason_ in ("patience", "max_epochs")


def test_internal_split_matches_the_functional_api(data):
    X, y, _ = data
    model = OrdinalClassifier(
        classes=CLASSES, validation_fraction=0.25, random_state=3, **FAST
    ).fit(X, y)
    train, valid = stratified_split(y, CLASSES, (0.75, 0.25), seed=3)
    result = fit(X[train], y[train], X[valid], y[valid], classes=CLASSES, seed=3, **FAST)
    np.testing.assert_array_equal(model.predict_proba(X), result.predictor.predict_proba(X))


def test_explicit_validation_rows_train_on_every_row_of_X(data):
    X, y, _ = data
    model = OrdinalClassifier(classes=CLASSES, **FAST).fit(
        X[:200], y[:200], X_val=X[200:], y_val=y[200:]
    )
    result = fit(X[:200], y[:200], X[200:], y[200:], classes=CLASSES, seed=0, **FAST)
    np.testing.assert_array_equal(model.predict_proba(X), result.predictor.predict_proba(X))


def test_auto_head_fits_every_head_and_keeps_the_best(data):
    X, y, _ = data
    model = OrdinalClassifier(head="auto", classes=CLASSES, hidden_dims=(4,), epochs=4).fit(X, y)
    assert tuple(model.head_scores_) == tuple(HEADS)
    assert model.head_ == min(model.head_scores_, key=model.head_scores_.__getitem__)


def test_a_sequence_of_heads_limits_the_candidates(data):
    X, y, _ = data
    model = OrdinalClassifier(head=["adjacent", "softmax"], classes=CLASSES, **FAST).fit(X, y)
    assert set(model.head_scores_) == {"adjacent", "softmax"}


# -- category order --------------------------------------------------------------


def test_integer_labels_are_ordered_numerically(data):
    X, _, y_int = data
    model = OrdinalClassifier(**FAST).fit(X, y_int)
    np.testing.assert_array_equal(model.classes_, [1, 2, 3])
    assert set(model.predict(X)) <= {1, 2, 3}


def test_an_ordered_categorical_supplies_its_order(data):
    pd = pytest.importorskip("pandas")
    X, y, _ = data
    reversed_order = CLASSES[::-1]
    y_cat = pd.Series(pd.Categorical(y, categories=reversed_order, ordered=True))
    model = OrdinalClassifier(**FAST).fit(X, y_cat)
    np.testing.assert_array_equal(model.classes_, reversed_order)


def test_string_labels_without_an_order_are_rejected(data):
    X, y, _ = data
    with pytest.raises(ValueError, match="category order is unknown"):
        OrdinalClassifier(**FAST).fit(X, y)


# -- prediction and scoring ---------------------------------------------------------


def test_prediction_methods_follow_the_predictor(data, fitted):
    X, _, _ = data
    p = fitted.predict_proba(X)
    np.testing.assert_allclose(p.sum(axis=1), 1.0)
    np.testing.assert_allclose(fitted.predict_log_proba(X), np.log(p))
    np.testing.assert_allclose(fitted.predict_cdf(X), np.cumsum(p, axis=1)[:, :-1])
    np.testing.assert_array_equal(fitted.predict(X), np.asarray(CLASSES)[p.argmax(axis=1)])
    assert set(fitted.predict(X, rule="median")) <= set(CLASSES)
    np.testing.assert_allclose(fitted.predict_expected(X, scores=[1, 2, 3]), p @ [1, 2, 3])
    assert fitted.sample(X, n_draws=2, seed=0).shape == (len(X), 2)


def test_score_is_the_mean_log_likelihood(data, fitted):
    X, y, _ = data
    assert fitted.score(X, y) == pytest.approx(-evaluate(fitted.predictor_, X, y)["nll"])
    w = np.linspace(0.1, 2.0, len(y))
    ranks = np.array([CLASSES.index(label) for label in y])
    log_p = fitted.predict_log_proba(X)
    expected = np.average(log_p[np.arange(len(y)), ranks], weights=w)
    assert fitted.score(X, y, sample_weight=w) == pytest.approx(expected)


def test_sample_weight_reaches_training(data):
    X, y, _ = data
    w = np.where(y == "high", 5.0, 1.0)
    plain = OrdinalClassifier(classes=CLASSES, **FAST).fit(X, y).predict_proba(X)
    weighted = (
        OrdinalClassifier(classes=CLASSES, **FAST).fit(X, y, sample_weight=w).predict_proba(X)
    )
    assert weighted[:, 2].mean() > plain[:, 2].mean()


def test_predicting_before_fit_raises_not_fitted(data):
    X, _, _ = data
    with pytest.raises(NotFittedError, match="not fitted yet"):
        OrdinalClassifier().predict(X)
    assert issubclass(NotFittedError, ValueError)
    assert issubclass(NotFittedError, AttributeError)


# -- feature names -------------------------------------------------------------------


def test_dataframe_columns_are_recorded_and_checked(data):
    pd = pytest.importorskip("pandas")
    X, y, _ = data
    frame = pd.DataFrame(X, columns=["a", "b", "c", "d"])
    model = OrdinalClassifier(classes=CLASSES, **FAST).fit(frame, y)
    np.testing.assert_array_equal(model.feature_names_in_, ["a", "b", "c", "d"])
    # A DataFrame's array is column-major, which can move float32 results in the last bits.
    np.testing.assert_allclose(model.predict_proba(frame), model.predict_proba(X), rtol=1e-6)
    with pytest.raises(ValueError, match="feature names differ"):
        model.predict(frame[["b", "a", "c", "d"]])
    model.fit(X, y)
    assert not hasattr(model, "feature_names_in_")


# -- parameters ------------------------------------------------------------------------


def test_get_params_and_set_params_round_trip():
    model = OrdinalClassifier(head="adjacent", epochs=7)
    params = model.get_params()
    assert params["head"] == "adjacent" and params["epochs"] == 7
    assert set(params) == {
        "head", "loss", "classes", "encoder", "hidden_dims", "head_options", "frequency_init",
        "epochs", "batch_size", "laplace",
        "learning_rate", "weight_decay", "optimizer", "optimizer_options", "patience",
        "min_delta", "validation_fraction",
        "standardize", "random_state", "verbose", "n_layers", "normalization",
        "activation", "dropout", "residual", "feature_gates", "categorical_features",
    }  # fmt: skip
    assert model.set_params(head="softmax", loss="rps") is model
    assert (model.head, model.loss) == ("softmax", "rps")
    assert OrdinalClassifier(**params).get_params() == params


def test_set_params_rejects_unknown_names():
    with pytest.raises(ValueError, match="Invalid parameter 'heads'"):
        OrdinalClassifier().set_params(heads="auto")


def test_repr_lists_only_changed_parameters():
    assert repr(OrdinalClassifier()) == "OrdinalClassifier()"
    assert (
        repr(OrdinalClassifier(head="auto", epochs=50))
        == "OrdinalClassifier(head='auto', epochs=50)"
    )


@pytest.mark.parametrize(
    ("params", "fit_kwargs", "message"),
    [
        ({"validation_fraction": 1.0}, {}, "validation_fraction"),
        ({"random_state": -1}, {}, "random_state"),
        ({"head": []}, {}, "at least one head"),
        ({}, {"X_val": np.zeros((2, 4))}, "together"),
        ({}, {"sample_weight_val": np.ones(2)}, "explicit X_val"),
    ],
)
def test_invalid_settings_are_rejected_in_fit(data, params, fit_kwargs, message):
    X, y, _ = data
    model = OrdinalClassifier(classes=CLASSES, **{**FAST, **params})
    with pytest.raises(ValueError, match=message):
        model.fit(X, y, **fit_kwargs)


def test_random_state_none_draws_a_fresh_seed(data):
    X, y, _ = data
    first = OrdinalClassifier(classes=CLASSES, random_state=None, **FAST).fit(X, y)
    second = OrdinalClassifier(classes=CLASSES, random_state=None, **FAST).fit(X, y)
    assert not np.array_equal(first.predict_proba(X), second.predict_proba(X))


def test_a_fitted_estimator_pickles(data, fitted):
    X, _, _ = data
    restored = pickle.loads(pickle.dumps(fitted))
    np.testing.assert_array_equal(restored.predict_proba(X), fitted.predict_proba(X))


# -- scikit-learn integration ------------------------------------------------------------


def test_clone_and_classifier_detection():
    pytest.importorskip("sklearn")
    from sklearn.base import clone, is_classifier

    model = OrdinalClassifier(head="continuation", hidden_dims=(4,))
    copy = clone(model)
    assert copy is not model
    assert copy.get_params() == model.get_params()
    assert is_classifier(model)


def test_check_is_fitted(data, fitted):
    pytest.importorskip("sklearn")
    from sklearn.exceptions import NotFittedError as SklearnNotFittedError
    from sklearn.utils.validation import check_is_fitted

    check_is_fitted(fitted)
    with pytest.raises(SklearnNotFittedError):
        check_is_fitted(OrdinalClassifier())


def test_pipeline_with_imputation_handles_missing_values(data):
    pytest.importorskip("sklearn")
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import make_pipeline

    X, y, _ = data
    X_missing = X.copy()
    X_missing[::7, 1] = np.nan
    pipeline = make_pipeline(SimpleImputer(), OrdinalClassifier(classes=CLASSES, **FAST))
    pipeline.fit(X_missing, y)
    assert pipeline.predict_proba(X_missing).shape == (len(X), 3)
    assert np.isfinite(pipeline.score(X_missing, y))


def test_grid_search_selects_by_cross_validated_log_likelihood(data):
    pytest.importorskip("sklearn")
    from sklearn.model_selection import GridSearchCV

    X, y, _ = data
    grid = {"head": ["proportional_odds", "softmax"]}
    search = GridSearchCV(OrdinalClassifier(classes=CLASSES, **FAST), grid, cv=2).fit(X, y)
    assert search.best_params_["head"] in grid["head"]
    assert search.best_estimator_.head_ == search.best_params_["head"]


def test_cross_val_score_uses_the_mean_log_likelihood(data):
    pytest.importorskip("sklearn")
    from sklearn.model_selection import cross_val_score

    X, y, _ = data
    scores = cross_val_score(OrdinalClassifier(classes=CLASSES, **FAST), X, y, cv=3)
    assert scores.shape == (3,)
    assert np.isfinite(scores).all() and (scores < 0).all()


# -- training status -------------------------------------------------------------------


def test_every_candidate_reports_its_training_status(data):
    X, y, _ = data
    heads = ["proportional_odds", "softmax"]
    with pytest.warns(ConvergenceWarning, match="reached the epoch limit") as record:
        model = OrdinalClassifier(
            head=heads, classes=CLASSES, hidden_dims=(4,), epochs=2, patience=50
        ).fit(X, y)
    assert "choice among heads" in str(record[0].message)
    assert list(model.head_results_) == heads
    for head, summary in model.head_results_.items():
        assert summary["stop_reason"] == "max_epochs"
        assert summary["epochs_run"] == 2
        assert summary["best_epoch"] in (1, 2)
        assert summary["valid_nll"] == model.head_scores_[head]
    sklearn_exceptions = pytest.importorskip("sklearn.exceptions")
    assert issubclass(record[0].category, sklearn_exceptions.ConvergenceWarning)


def test_early_stopping_does_not_warn(data):
    X, y, _ = data
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model = OrdinalClassifier(
            classes=CLASSES, hidden_dims=(4,), epochs=2000, patience=3, learning_rate=0.05
        ).fit(X, y)
    assert model.head_results_[model.head_]["stop_reason"] == "patience"


# -- evaluation and scoring ------------------------------------------------------------


def test_evaluate_accepts_a_fitted_estimator_with_inferred_classes(data):
    X, _, y_int = data
    model = OrdinalClassifier(**FAST).fit(X, y_int)  # classes=None; classes_ inferred
    assert evaluate(model, X, y_int) == evaluate(model.predictor_, X, y_int)
    pipeline_module = pytest.importorskip("sklearn.pipeline")
    preprocessing = pytest.importorskip("sklearn.preprocessing")
    pipeline = pipeline_module.make_pipeline(
        preprocessing.StandardScaler(), OrdinalClassifier(**FAST)
    ).fit(X, y_int)
    assert set(evaluate(pipeline, X, y_int)) == {"nll", "rps", "accuracy", "rank_mae"}


def test_reversed_views_are_accepted(data, fitted):
    """NumPy views with negative strides, such as X[::-1], reach torch as copies."""
    X, y, _ = data
    np.testing.assert_allclose(
        fitted.predict_proba(X[::-1]), fitted.predict_proba(X)[::-1], rtol=1e-6
    )
    fit(
        X[::-1],
        y[::-1],
        X[:, ::-1][:50, ::-1],
        y[:50],
        classes=CLASSES,
        sample_weight=np.ones(300)[::-1],
        **FAST,
    )
    log_p = fitted.predict_log_proba(X)
    forward = score_predictions(log_p, y, classes=CLASSES)
    backward = score_predictions(log_p[:, ::-1], y, classes=CLASSES[::-1])
    for metric in ("nll", "rps", "accuracy"):
        assert backward[metric] == pytest.approx(forward[metric])
    calibration(log_p[:, ::-1], y, classes=CLASSES[::-1])


# scikit-learn's log loss also checks that rows sum to one with float64 tolerance;
# probabilities computed in float32 differ from one in the last bits.
@pytest.mark.filterwarnings("ignore:The y_(prob|pred) values do not sum to one")
def test_ordinal_scorer_pairs_columns_with_the_category_order(data, fitted):
    metrics = pytest.importorskip("sklearn.metrics")
    X, y, _ = data
    # CLASSES are not in alphabetical order, so scikit-learn's own scorer, which
    # assumes sorted columns, misreads the probabilities. ordinal_scorer does not.
    assert ordinal_scorer("nll")(fitted, X, y) == pytest.approx(fitted.score(X, y))
    assert metrics.get_scorer("neg_log_loss")(fitted, X, y) != pytest.approx(fitted.score(X, y))
    scores = evaluate(fitted, X, y)
    assert ordinal_scorer("rps")(fitted, X, y) == pytest.approx(-scores["rps"])
    assert ordinal_scorer("rank_mae")(fitted, X, y) == pytest.approx(-scores["rank_mae"])
    assert ordinal_scorer("accuracy")(fitted, X, y) == pytest.approx(scores["accuracy"])
    restored = pickle.loads(pickle.dumps(ordinal_scorer("rps")))
    assert restored(fitted, X, y) == ordinal_scorer("rps")(fitted, X, y)
    assert repr(restored) == "ordinal_scorer('rps')"
    with pytest.raises(ValueError, match="Unknown metric 'log_loss'"):
        ordinal_scorer("log_loss")


def test_ordinal_scorers_in_a_multi_metric_grid_search(data):
    model_selection = pytest.importorskip("sklearn.model_selection")
    X, y, _ = data
    search = model_selection.GridSearchCV(
        OrdinalClassifier(classes=CLASSES, **FAST),
        {"head": ["proportional_odds", "adjacent"]},
        cv=3,
        scoring={"log_likelihood": ordinal_scorer(), "rps": ordinal_scorer("rps")},
        refit="log_likelihood",
    ).fit(X, y)
    assert {"mean_test_log_likelihood", "mean_test_rps"} <= set(search.cv_results_)
    best = int(np.argmax(search.cv_results_["mean_test_log_likelihood"]))
    assert search.best_params_ == search.cv_results_["params"][best]
