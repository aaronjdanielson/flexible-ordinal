"""Use OrdinalClassifier in scikit-learn: preprocessing, cross-validation and grid search.

Needs scikit-learn: pip install "flexible-ordinal[benchmark]".
"""

import numpy as np
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from flexible_ordinal import OrdinalClassifier, ordinal_scorer, score_predictions

CLASSES = ["very unhappy", "unhappy", "neutral", "happy", "very happy"]


def simulate(n, rng):
    """Satisfaction from age, monthly spend and a plan code, with missing spend values."""
    age = rng.uniform(18, 80, n)
    spend = rng.lognormal(3.0, 0.6, n)
    plan = rng.integers(0, 3, n)  # 0 basic, 1 plus, 2 premium
    latent = (
        0.05 * (age - 50)
        + 1.5 * (np.log(spend) - 3.0)
        + np.array([-1.0, 0.2, 1.4])[plan]
        + rng.logistic(size=n)
    )
    y = np.asarray(CLASSES)[np.digitize(latent, [-1.5, -0.5, 0.5, 1.5])]
    X = np.column_stack([age, spend, plan]).astype(float)
    X[rng.random(n) < 0.1, 1] = np.nan  # 10% of spend values are missing
    return X, y


def main():
    torch.set_num_threads(1)
    rng = np.random.default_rng(0)
    X, y = simulate(1500, rng)
    X_train, y_train, X_test, y_test = X[:1200], y[:1200], X[1200:], y[1200:]

    # Impute spend (with a missing-value indicator) and one-hot encode the plan code.
    # The classifier standardizes numeric inputs itself, so no scaler is needed.
    preprocess = ColumnTransformer(
        [
            ("numeric", SimpleImputer(strategy="median", add_indicator=True), [0, 1]),
            ("plan", OneHotEncoder(handle_unknown="ignore", sparse_output=False), [2]),
        ]
    )
    # Labels are strings, so `classes` supplies their order, lowest to highest.
    model = OrdinalClassifier(classes=CLASSES, epochs=600, patience=20, random_state=0)
    pipeline = make_pipeline(preprocess, model)

    # OrdinalClassifier.score is the mean log-likelihood, so higher is better. Use
    # ordinal_scorer for other metrics: scikit-learn's own probability scorers assume
    # alphabetically sorted columns, which these string labels do not follow.
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=0)
    rps = cross_val_score(pipeline, X_train, y_train, cv=folds, scoring=ordinal_scorer("rps"))
    print(f"Cross-validated RPS: {-rps.mean():.4f} (+/- {rps.std():.4f})")

    # Choose the head and the network width by cross-validated log-likelihood.
    grid = {
        "ordinalclassifier__head": ["proportional_odds", "cumulative", "log_concave"],
        "ordinalclassifier__hidden_dims": [(16,), (32, 32)],
    }
    search = GridSearchCV(pipeline, grid, cv=folds).fit(X_train, y_train)
    print("Best settings:", search.best_params_)
    for params, score in zip(
        search.cv_results_["params"], search.cv_results_["mean_test_score"], strict=True
    ):
        print(
            f"  {params['ordinalclassifier__head']:18s} "
            f"{params['ordinalclassifier__hidden_dims']!s:9s} log-likelihood {score:.4f}"
        )

    # The pipeline forwards predict, predict_proba and predict_log_proba. For the
    # estimator's other methods, transform the rows first and call its last step.
    best = search.best_estimator_
    log_p = best.predict_log_proba(X_test)
    print("Test scores:", score_predictions(log_p, y_test, classes=CLASSES))
    rows = best[:-1].transform(X_test[:3])
    expected = best[-1].predict_expected(rows, scores=[1, 2, 3, 4, 5])
    print("Expected rating on a 1-5 scale for three test rows:", expected.round(2))
    print("Median category:", best[-1].predict(rows, rule="median"))


if __name__ == "__main__":
    main()
