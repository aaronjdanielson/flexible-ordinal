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

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from .data import Label, class_order, labels

try:
    from sklearn.ensemble import HistGradientBoostingClassifier
except ModuleNotFoundError as error:  # optional dependency
    raise ModuleNotFoundError(
        "flexible_ordinal.gbm needs scikit-learn. Install the extra with "
        "`pip install 'flexible-ordinal[benchmark]'`."
    ) from error

STAGE = 25  # iterations added per warm-start round
MIN_IMPROVEMENT = 1e-5  # validation-loss gain that resets the patience counter


def _stages(max_iter: int) -> list[int]:
    """Ensemble sizes to evaluate: every STAGE iterations, ending exactly at max_iter."""
    stages = list(range(STAGE, max_iter + 1, STAGE))
    if not stages or stages[-1] != max_iter:
        stages.append(max_iter)
    return stages


def _validation_nll(model, X_valid, y_valid) -> float:
    """Mean negative log probability of the validation labels.

    Every validation label is known to be one of `model.classes_` (checked by the
    callers), so `searchsorted` locates its column exactly. For the binary
    Frank-Hall tasks this is the binary log loss.
    """
    probability = model.predict_proba(X_valid)
    index = np.searchsorted(model.classes_, y_valid)
    observed = probability[np.arange(len(y_valid)), index]
    return float(-np.log(np.clip(observed, 1e-12, None)).mean())  # loss only; never the output


def _fit_staged(X_train, y_train, X_valid, y_valid, max_iter, patience, seed, **kwargs):
    """Grow the ensemble in stages, keeping the iteration with the best validation loss.

    sklearn's own early stopping carves a validation set out of the training rows;
    using the caller's split instead keeps every method on identical data.

    Returns the refitted model, the selected size, the validation history, and
    the stop reason: "patience" if `patience` evaluations passed without
    improvement, "max_iter" if the search reached `max_iter` first. The last
    history entry is the largest size evaluated, which exceeds the selected size
    whenever the search continued past its best stage.
    """
    model = HistGradientBoostingClassifier(
        warm_start=True,
        early_stopping=False,
        max_iter=STAGE,
        random_state=seed,
        **kwargs,
    )
    stages = _stages(max_iter)
    best = {"loss": np.inf, "iterations": stages[0]}
    history, stale = [], 0
    stop_reason = "max_iter"
    for iterations in stages:
        model.set_params(max_iter=iterations)
        model.fit(X_train, y_train)
        loss = _validation_nll(model, X_valid, y_valid)
        history.append({"iterations": iterations, "valid_loss": loss})
        if loss < best["loss"] - MIN_IMPROVEMENT:
            best, stale = {"loss": loss, "iterations": iterations}, 0
        else:
            stale += 1
            if stale >= patience:
                stop_reason = "patience"
                break
    # Refit at the selected size; warm_start cannot shrink an ensemble.
    final = HistGradientBoostingClassifier(
        max_iter=best["iterations"],
        early_stopping=False,
        random_state=seed,
        **kwargs,
    )
    final.fit(X_train, y_train)
    return final, best["iterations"], history, stop_reason


def _check_settings(max_iter: int, patience: int, floor: float | None = None) -> None:
    if max_iter < 1 or patience < 1:
        raise ValueError("max_iter and patience must be positive.")
    if floor is not None and not 0 <= floor < 1:
        raise ValueError(f"floor must lie in [0, 1); got {floor!r}.")


def _ranks(X, y, classes, name: str) -> np.ndarray:
    """Zero-based ranks, with the same label checks and messages as `fit`."""
    return labels(y, classes, len(np.asarray(X)), name=name).numpy()


@dataclass
class GBMPredictor:
    """A fitted GBM helper with the Predictor surface that `evaluate` needs.

    Attributes
    ----------
    log_proba : ndarray or None
        Category log probabilities for the ``X_test`` passed at fit time, or
        None if none was passed.
    classes : tuple
        Category labels from lowest to highest; columns follow this order.
    best_iterations : int
        Selected ensemble size (for Frank-Hall, the largest over thresholds).
    history : list
        Validation-loss history (for Frank-Hall, one list per threshold, empty
        for a threshold that every training row falls on one side of).
    diagnostics : dict
        Method-specific counts for the ``X_test`` rows, e.g. Frank-Hall crossings.
    stages_run : int
        Largest ensemble size the validation search evaluated, which can exceed
        `best_iterations` (for Frank-Hall, the largest over thresholds).
    stop_reason : {"patience", "max_iter", "constant"}
        "patience" if the search stopped after `patience` evaluations without
        improvement, "max_iter" if it reached `max_iter` first. For Frank-Hall,
        "max_iter" if any threshold reached it, and "constant" if no threshold
        needed a model.
    thresholds : list of dict
        Frank-Hall only: per threshold k, the event ``Y > above`` and its
        ``best_iterations``, ``stages_run`` and ``stop_reason`` ("constant", with
        zero sizes, for a threshold that every training row falls on one side of).
    """

    log_proba: np.ndarray | None
    classes: tuple[Label, ...]
    best_iterations: int
    history: list
    diagnostics: dict = field(default_factory=dict)
    predict_fn: Callable[[np.ndarray], np.ndarray] | None = field(
        default=None,
        repr=False,
        compare=False,
    )
    stages_run: int = 0
    stop_reason: str = "max_iter"
    thresholds: list[dict[str, Any]] = field(default_factory=list)

    def predict_log_proba(self, X: ArrayLike | None = None) -> np.ndarray:
        """Log probabilities for new rows, or the stored ``X_test`` predictions if X is None."""
        if X is None:
            if self.log_proba is None:
                raise ValueError("No X_test was given at fit time; pass the rows to predict.")
            return self.log_proba
        if self.predict_fn is None:
            raise ValueError("This GBMPredictor holds stored predictions only.")
        return self.predict_fn(np.asarray(X))

    def predict_proba(self, X: ArrayLike | None = None) -> np.ndarray:
        """Category probabilities; see `predict_log_proba`."""
        return np.exp(self.predict_log_proba(X))


def fit_multiclass_gbm(
    X_train: ArrayLike,
    y_train: ArrayLike,
    X_valid: ArrayLike,
    y_valid: ArrayLike,
    X_test: ArrayLike | None = None,
    *,
    classes: Sequence[Label],
    max_iter: int = 500,
    patience: int = 5,
    seed: int = 0,
    **kwargs: Any,
) -> GBMPredictor:
    """A plain multiclass GBM: the strong tabular control, invariant to class order.

    The ensemble size is chosen by validation categorical NLL, evaluated every
    25 iterations up to `max_iter`, stopping after `patience` evaluations
    without improvement. Extra keyword arguments go to
    `sklearn.ensemble.HistGradientBoostingClassifier`.
    """
    classes = class_order(classes)
    _check_settings(max_iter, patience)
    ranks_train = _ranks(X_train, y_train, classes, "y_train")
    ranks_valid = _ranks(X_valid, y_valid, classes, "y_valid")
    missing = [label for rank, label in enumerate(classes) if not (ranks_train == rank).any()]
    if missing:
        raise ValueError(
            "Every declared category needs at least one training observation; "
            f"missing from y_train: {missing!r}."
        )
    # Encode each label by its position in sorted(classes), which is the encoding
    # sklearn would derive from the raw labels. It does not depend on the declared
    # order, so permuting `classes` permutes the output columns and changes nothing
    # else, bit for bit. Integer codes also accept any label type `fit` accepts,
    # including object arrays that sklearn cannot classify by type.
    canonical = {label: code for code, label in enumerate(sorted(classes))}
    to_code = np.asarray([canonical[label] for label in classes])
    model, iterations, history, stop_reason = _fit_staged(
        X_train,
        to_code[ranks_train],
        X_valid,
        to_code[ranks_valid],
        max_iter,
        patience,
        seed,
        **kwargs,
    )

    def predict_fn(X: np.ndarray) -> np.ndarray:
        with np.errstate(divide="ignore"):
            return np.log(model.predict_proba(X)[:, to_code])

    log_proba = None if X_test is None else predict_fn(np.asarray(X_test))
    diagnostics = {}
    if log_proba is not None:
        diagnostics["zero_probability_cells"] = int(np.isneginf(log_proba).sum())
    return GBMPredictor(
        log_proba,
        classes,
        iterations,
        history,
        diagnostics,
        predict_fn,
        stages_run=history[-1]["iterations"],
        stop_reason=stop_reason,
    )


def _frank_hall(raw: np.ndarray, floor: float | None) -> tuple[np.ndarray, dict]:
    """Category log probabilities and crossing diagnostics from raw survival columns."""
    crossings = int((np.diff(raw, axis=1) > 0).sum())
    rows_crossing = int((np.diff(raw, axis=1) > 0).any(axis=1).sum())
    projected = np.minimum.accumulate(raw, axis=1)  # named monotone projection
    padded = np.column_stack([np.ones(len(projected)), projected, np.zeros(len(projected))])
    probability = -np.diff(padded, axis=1)
    negative_before = int(
        (-np.diff(np.column_stack([np.ones(len(raw)), raw, np.zeros(len(raw))]), axis=1) < 0).sum()
    )
    # After the projection the survival curve is non-increasing, so differencing
    # the padded curve telescopes to a non-negative vector summing to one. Assert
    # that rather than clipping and renormalizing, which would hide a failure.
    if probability.min() < -1e-12:
        raise FloatingPointError("Monotone projection left negative mass.")
    totals = probability.sum(axis=1)
    if not np.allclose(totals, 1.0, atol=1e-9):
        raise FloatingPointError(f"Projected rows sum to {totals.min()}..{totals.max()}.")
    probability = np.clip(probability, 0.0, None)  # -0.0 tidy-up only
    if floor:
        probability = (1.0 - floor) * probability + floor / probability.shape[1]
    with np.errstate(divide="ignore"):
        log_proba = np.log(probability)
    diagnostics = {
        "crossing_pairs": crossings,
        "rows_with_a_crossing": rows_crossing,
        "row_fraction_crossing": rows_crossing / len(raw),
        "negative_cells_before_projection": negative_before,
        "zero_probability_cells": int((probability == 0).sum()),
        "floor": floor,
    }
    return log_proba, diagnostics


def fit_ordinal_gbm(
    X_train: ArrayLike,
    y_train: ArrayLike,
    X_valid: ArrayLike,
    y_valid: ArrayLike,
    X_test: ArrayLike | None = None,
    *,
    classes: Sequence[Label],
    max_iter: int = 500,
    patience: int = 5,
    seed: int = 0,
    floor: float | None = None,
    **kwargs: Any,
) -> GBMPredictor:
    """Frank-Hall: K-1 binary GBMs for P(Y > k), differenced into class probabilities.

    Reports the crossing rate before repair. The repair enforces a non-increasing
    survival curve by running minimum -- an explicit monotone projection, applied
    after the raw behaviour has been measured. Each binary model's size is
    selected by its own validation binary log loss, not by the categorical NLL
    of the final distribution.

    A repaired crossing leaves a category with probability exactly zero, so if that
    category is then observed the log score is -inf and test NLL is undefined. That
    is a property of the decomposition, reported rather than hidden. `floor` opts
    into a named uniform smoothing, p <- (1 - floor) * p + floor / K, which makes
    NLL finite at the cost of no longer scoring the method as specified; the value
    used is recorded in the diagnostics. RPS, accuracy and rank MAE stay finite
    without it, so the comparison does not depend on smoothing.
    """
    classes = class_order(classes)
    _check_settings(max_iter, patience, floor)
    ranks = {
        "train": _ranks(X_train, y_train, classes, "y_train"),
        "valid": _ranks(X_valid, y_valid, classes, "y_valid"),
    }

    # Per threshold: a fitted binary model, or a constant survival probability
    # when every training row falls on one side of it.
    thresholds: list[Any] = []
    iterations: list[int] = []
    histories: list[list[dict[str, float]]] = []
    searches: list[dict[str, Any]] = []
    for k in range(len(classes) - 1):
        binary_train = (ranks["train"] > k).astype(int)
        binary_valid = (ranks["valid"] > k).astype(int)
        if len(np.unique(binary_train)) < 2:
            thresholds.append(float(binary_train[0]))
            iterations.append(0)
            histories.append([])
            searches.append(
                {
                    "above": classes[k],
                    "best_iterations": 0,
                    "stages_run": 0,
                    "stop_reason": "constant",
                }
            )
            continue
        model, best, history, stop_reason = _fit_staged(
            X_train,
            binary_train,
            X_valid,
            binary_valid,
            max_iter,
            patience,
            seed,
            **kwargs,
        )
        thresholds.append(model)
        iterations.append(best)
        histories.append(history)
        searches.append(
            {
                "above": classes[k],
                "best_iterations": best,
                "stages_run": history[-1]["iterations"],
                "stop_reason": stop_reason,
            }
        )

    def survival(X: np.ndarray) -> np.ndarray:
        """Raw (rows, K-1) estimates of q_k = P(Y > k), before any repair."""
        return np.column_stack(
            [
                np.full(len(X), threshold)
                if isinstance(threshold, float)
                else threshold.predict_proba(X)[:, 1]
                for threshold in thresholds
            ]
        )

    def predict_fn(X: np.ndarray) -> np.ndarray:
        return _frank_hall(survival(X), floor)[0]

    if X_test is None:
        log_proba, diagnostics = None, {"floor": floor}
    else:
        log_proba, diagnostics = _frank_hall(survival(np.asarray(X_test)), floor)
    reasons = {search["stop_reason"] for search in searches}
    overall = next((reason for reason in ("max_iter", "patience") if reason in reasons), "constant")
    return GBMPredictor(
        log_proba,
        classes,
        int(max(iterations)),
        histories,
        diagnostics,
        predict_fn,
        stages_run=max(search["stages_run"] for search in searches),
        stop_reason=overall,
        thresholds=searches,
    )
