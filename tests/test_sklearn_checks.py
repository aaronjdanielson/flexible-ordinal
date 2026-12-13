"""scikit-learn's own estimator checks, run against OrdinalClassifier.

Skipped without scikit-learn 1.6 or later, which added the expected-failure list.
"""

import pytest

pytest.importorskip("sklearn", minversion="1.6")

from sklearn.utils.estimator_checks import parametrize_with_checks

from flexible_ordinal import OrdinalClassifier

EXPECTED_FAILURES = {
    "check_classifiers_classes": (
        "The check fits unordered string labels; an ordinal model needs their order "
        "through classes= and does not guess one."
    ),
    "check_sample_weight_equivalence_on_dense_data": (
        "Minibatch training with early stopping on a held-out split cannot make integer "
        "weights bit-identical to repeated rows."
    ),
}


@parametrize_with_checks(
    [OrdinalClassifier(hidden_dims=(8,), epochs=20, patience=5)],
    expected_failed_checks=lambda estimator: EXPECTED_FAILURES,
)
def test_scikit_learn_estimator_checks(estimator, check):
    check(estimator)
