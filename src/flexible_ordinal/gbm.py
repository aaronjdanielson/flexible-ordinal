"""Gradient-boosted competitors: a generic multiclass GBM and a Frank-Hall ordinal GBM.

Requires the optional `benchmark` extra (scikit-learn).

Both use the same histogram gradient-boosting base learner, so the pair isolates
the ordinal decomposition exactly as `softmax` and `proportional_odds` isolate the
neural head. Early stopping uses the caller's validation split, not an internal
resample, so the protocol matches the neural runs.

The Frank-Hall construction trains K-1 independent binary classifiers for the
events Y > k and differences their cumulative probabilities. Nothing ties those
classifiers together, so the estimated survival curve can rise -- q_k > q_{k-1} --
which makes a differenced category probability negative. That is a real property
of the method, not a bug to be hidden: the crossing rate is measured and reported,
and the repair is a named, explicit monotone projection rather than a silent clip.
"""

from dataclasses import dataclass, field

import numpy as np

from .data import class_order

try:
    from sklearn.ensemble import HistGradientBoostingClassifier
except ModuleNotFoundError as error:        # optional dependency
    raise ModuleNotFoundError(
        "flexible_ordinal.gbm needs scikit-learn. Install the extra with "
        "`pip install 'flexible-ordinal[benchmark]'`."
    ) from error

STAGE = 25          # iterations added per warm-start round


def _binary_log_loss(probability, outcome):
    p = np.clip(probability, 1e-12, 1 - 1e-12)      # loss only; never the output
    return float(-(outcome * np.log(p) + (1 - outcome) * np.log(1 - p)).mean())


def _fit_staged(X_train, y_train, X_valid, y_valid, max_iter, patience, seed, **kwargs):
    """Grow the ensemble in stages, keeping the iteration with the best validation loss.

    sklearn's own early stopping carves a validation set out of the training rows;
    using the caller's split instead keeps every method on identical data.
    """
    model = HistGradientBoostingClassifier(
        warm_start=True, early_stopping=False, max_iter=STAGE,
        random_state=seed, **kwargs,
    )
    best = {"loss": np.inf, "iterations": STAGE}
    history, stale = [], 0
    for iterations in range(STAGE, max_iter + 1, STAGE):
        model.set_params(max_iter=iterations)
        model.fit(X_train, y_train)
        probability = model.predict_proba(X_valid)
        if probability.shape[1] == 2:
            loss = _binary_log_loss(probability[:, 1], y_valid)
        else:
            index = np.searchsorted(model.classes_, y_valid)
            loss = float(-np.log(np.clip(
                probability[np.arange(len(y_valid)), index], 1e-12, None)).mean())
        history.append({"iterations": iterations, "valid_loss": loss})
        if loss < best["loss"] - 1e-5:
            best, stale = {"loss": loss, "iterations": iterations}, 0
        else:
            stale += 1
            if stale >= patience:
                break
    # Refit at the selected size; warm_start cannot shrink an ensemble.
    final = HistGradientBoostingClassifier(
        max_iter=best["iterations"], early_stopping=False, random_state=seed, **kwargs,
    )
    final.fit(X_train, y_train)
    return final, best["iterations"], history


@dataclass
class GBMPredictor:
    """Exposes the Predictor surface that `evaluate` needs."""

    log_proba: np.ndarray
    classes: tuple
    best_iterations: int
    history: list
    diagnostics: dict = field(default_factory=dict)

    def predict_log_proba(self, X=None):
        return self.log_proba


def fit_multiclass_gbm(X_train, y_train, X_valid, y_valid, X_test, *, classes,
                       max_iter=500, patience=5, seed=0, **kwargs):
    """A plain multiclass GBM: the strong tabular control, invariant to class order."""
    classes = class_order(classes)
    model, iterations, history = _fit_staged(
        X_train, y_train, X_valid, y_valid, max_iter, patience, seed, **kwargs,
    )
    probability = model.predict_proba(X_test)
    # sklearn orders columns by its own sorted classes_; restore the declared order.
    columns = [list(model.classes_).index(label) for label in classes]
    probability = probability[:, columns]
    return GBMPredictor(
        np.log(probability), classes, iterations, history,
        {"zero_probability_cells": int((probability == 0).sum())},
    )


def fit_ordinal_gbm(X_train, y_train, X_valid, y_valid, X_test, *, classes,
                    max_iter=500, patience=5, seed=0, floor=None, **kwargs):
    """Frank-Hall: K-1 binary GBMs for P(Y > k), differenced into class probabilities.

    Reports the crossing rate before repair. The repair enforces a non-increasing
    survival curve by running minimum -- an explicit monotone projection, applied
    after the raw behaviour has been measured.

    A repaired crossing leaves a category with probability exactly zero, so if that
    category is then observed the log score is -inf and test NLL is undefined. That
    is a property of the decomposition, reported rather than hidden. `floor` opts
    into a named uniform smoothing, p <- (1 - floor) * p + floor / K, which makes
    NLL finite at the cost of no longer scoring the method as specified; the value
    used is recorded in the diagnostics. RPS, accuracy and rank MAE stay finite
    without it, so the comparison does not depend on smoothing.
    """
    classes = class_order(classes)
    lookup = {label: index for index, label in enumerate(classes)}
    ranks = {split: np.asarray([lookup[v] for v in values])
             for split, values in [("train", y_train), ("valid", y_valid)]}

    survival, iterations, histories = [], [], []
    for k in range(len(classes) - 1):
        binary_train = (ranks["train"] > k).astype(int)
        binary_valid = (ranks["valid"] > k).astype(int)
        if len(np.unique(binary_train)) < 2:
            # Degenerate threshold: every training row falls on one side.
            survival.append(np.full(len(X_test), float(binary_train[0])))
            iterations.append(0)
            continue
        model, best, history = _fit_staged(
            X_train, binary_train, X_valid, binary_valid,
            max_iter, patience, seed, **kwargs,
        )
        survival.append(model.predict_proba(X_test)[:, 1])
        iterations.append(best)
        histories.append(history)

    raw = np.column_stack(survival)                      # (rows, K-1), q_k = P(Y > k)
    crossings = int((np.diff(raw, axis=1) > 0).sum())
    rows_crossing = int((np.diff(raw, axis=1) > 0).any(axis=1).sum())
    projected = np.minimum.accumulate(raw, axis=1)       # named monotone projection
    padded = np.column_stack([np.ones(len(projected)), projected, np.zeros(len(projected))])
    probability = -np.diff(padded, axis=1)
    negative_before = int((-np.diff(
        np.column_stack([np.ones(len(raw)), raw, np.zeros(len(raw))]), axis=1) < 0).sum())
    # After the projection the survival curve is non-increasing, so differencing
    # the padded curve telescopes to a non-negative vector summing to one. Assert
    # that rather than clipping and renormalizing, which would hide a failure.
    if probability.min() < -1e-12:
        raise FloatingPointError("Monotone projection left negative mass.")
    totals = probability.sum(axis=1)
    if not np.allclose(totals, 1.0, atol=1e-9):
        raise FloatingPointError(f"Projected rows sum to {totals.min()}..{totals.max()}.")
    probability = np.clip(probability, 0.0, None)        # -0.0 tidy-up only
    if floor:
        probability = (1.0 - floor) * probability + floor / probability.shape[1]
    with np.errstate(divide="ignore"):
        log_proba = np.log(probability)
    return GBMPredictor(
        log_proba, classes, int(np.max(iterations)) if iterations else 0, histories,
        {
            "crossing_pairs": crossings,
            "rows_with_a_crossing": rows_crossing,
            "row_fraction_crossing": rows_crossing / len(raw),
            "negative_cells_before_projection": negative_before,
            "zero_probability_cells": int((probability == 0).sum()),
            "floor": floor,
        },
    )
