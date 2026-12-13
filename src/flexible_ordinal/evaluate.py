"""Metrics from a held-out dataset; no fitting, tuning, or probability clipping."""

from __future__ import annotations

import numbers
from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np
import torch
from numpy.typing import ArrayLike

from .data import Label, class_order, labels
from .heads import assert_normalized
from .losses import rps as rps_loss
from .predict import median_ranks


class SupportsLogProba(Protocol):
    """Anything `evaluate` can score: a `Predictor`, stored predictions, or a GBM helper."""

    classes: tuple[Label, ...]

    def predict_log_proba(self, X: Any) -> np.ndarray: ...


class SupportsFittedLogProba(Protocol):
    """A fitted estimator: `OrdinalClassifier`, or a scikit-learn Pipeline ending in one."""

    classes_: Any

    def predict_log_proba(self, X: Any) -> np.ndarray: ...


def _classes_of(predictor: SupportsLogProba | SupportsFittedLogProba) -> tuple[Label, ...]:
    """The column order: a fitted estimator's ``classes_``, else ``classes``.

    An estimator also has a ``classes`` constructor argument, which is None when
    the order was inferred, so ``classes_`` is checked first.
    """
    fitted = getattr(predictor, "classes_", None)
    classes = fitted if fitted is not None else getattr(predictor, "classes", None)
    if classes is None:
        raise ValueError("The predictor must provide classes_ or classes in ordinal order.")
    return class_order(classes)


def evaluate(
    predictor: SupportsLogProba | SupportsFittedLogProba, X: ArrayLike, y: ArrayLike
) -> dict[str, float]:
    """Score predictions for held-out rows.

    NLL is computed directly from stable log probabilities. Rank MAE uses positions
    in the explicit class order, not numerical distances between class labels.
    Every row counts equally; there are no row weights.

    Parameters
    ----------
    predictor : Predictor, OrdinalClassifier, or compatible
        Any object with ``predict_log_proba(X)`` and either ``classes_`` (a
        fitted estimator, or a scikit-learn Pipeline ending in one) or
        ``classes``.
    X : array-like of shape (n_rows, n_features)
        Held-out features.
    y : array-like of shape (n_rows,)
        Held-out labels, each one of the predictor's classes.

    Returns
    -------
    dict
        ``nll``: mean negative log probability of the observed category (nats).
        ``rps``: ranked probability score, normalized by K-1.
        ``accuracy``: fraction correct under the mode rule.
        ``rank_mae``: mean absolute rank error of the median-rule prediction.
        Lower is better for all but accuracy.
    """
    classes = _classes_of(predictor)
    log_p = np.ascontiguousarray(predictor.predict_log_proba(X), dtype=np.float64)
    return _scores(log_p, labels(y, classes, len(log_p)).numpy())


def _scores(log_p: np.ndarray, ranks: np.ndarray) -> dict[str, float]:
    """The `evaluate` metrics for (rows, K) log probabilities and zero-based ranks."""
    p = np.exp(log_p)
    median = median_ranks(p)
    # Share one RPS definition with training rather than restating it here.
    rps = rps_loss(torch.from_numpy(log_p), torch.from_numpy(ranks))
    return {
        "nll": float(-log_p[np.arange(len(ranks)), ranks].mean()),
        "rps": float(rps),
        "accuracy": float((p.argmax(axis=1) == ranks).mean()),
        "rank_mae": float(np.abs(median - ranks).mean()),
    }


class StoredPredictions:
    """Saved log probabilities presented as a Predictor for scoring.

    `evaluate` only needs `predict_log_proba` and `classes`, so an array read back
    from disk can be scored by exactly the same code that scored the live fit.
    Columns must already be in the order given by `classes`; a permuted run must
    map back to the original order before storing.
    """

    def __init__(self, log_proba: ArrayLike, classes: Sequence[Label]) -> None:
        # A contiguous copy if needed: torch rejects negative strides, as in X[:, ::-1].
        self.log_proba: np.ndarray = np.ascontiguousarray(log_proba, dtype=np.float64)
        if self.log_proba.ndim != 2:
            raise ValueError("log_proba must be a (rows, K) matrix.")
        self.classes: tuple[Label, ...] = class_order(classes)
        if self.log_proba.shape[1] != len(self.classes):
            raise ValueError("log_proba columns must match the number of classes.")
        assert_normalized(torch.from_numpy(self.log_proba))

    def __repr__(self) -> str:
        return f"StoredPredictions(rows={len(self.log_proba)}, classes={self.classes!r})"

    def predict_log_proba(self, X: Any = None) -> np.ndarray:
        return self.log_proba


def score_predictions(
    log_proba: ArrayLike,
    y: ArrayLike,
    classes: Sequence[Label],
) -> dict[str, float]:
    """Score saved (rows, K) log probabilities without refitting anything.

    Returns the same metrics as `evaluate`, with every row counted equally.
    Columns must follow `classes`.
    """
    stored = StoredPredictions(log_proba, classes)
    return _scores(stored.log_proba, labels(y, stored.classes, len(stored.log_proba)).numpy())


def _bin_events(probability, outcome, n_bins):
    """Equal-width reliability bins for one binary event.

    Returns (rows, weighted_gap). Empty bins are omitted from the table and
    contribute nothing to the gap, so the statistic is bin-dependent by design.
    """
    index = np.clip((probability * n_bins).astype(int), 0, n_bins - 1)
    rows, total = [], 0.0
    for b in range(n_bins):
        mask = index == b
        count = int(mask.sum())
        if count == 0:
            continue
        predicted = float(probability[mask].mean())
        observed = float(outcome[mask].mean())
        total += count * abs(predicted - observed)
        rows.append(
            {
                "bin": b,
                "bin_left": b / n_bins,
                "bin_right": (b + 1) / n_bins,
                "count": count,
                "mean_predicted": predicted,
                "observed_frequency": observed,
            }
        )
    return rows, total / len(probability)


def calibration(
    log_proba: ArrayLike,
    y: ArrayLike,
    classes: Sequence[Label],
    n_bins: int = 10,
) -> dict[str, Any]:
    """Per-boundary and class-wise reliability tables with bin counts.

    Cumulative bins score each event Y <= k; class-wise bins score each event
    Y == class. Both are reported because good cumulative calibration does not
    imply accurate rare-class mass.

    The scalar summaries depend on the binning and are biased upward in finite
    samples: a perfectly calibrated predictor usually still shows a positive
    gap. Its size depends on the number of rows, bins, and categories and on
    how the forecasts are distributed (deterministic, correct forecasts show
    none), so there is no generic threshold for a good score. Compare the
    scalars only between predictors scored on the same rows, and prefer the
    returned bin tables. Every row counts equally; there are no row weights.

    Parameters
    ----------
    log_proba : array-like of shape (n_rows, K)
        Category log probabilities with columns in `classes` order.
    y : array-like of shape (n_rows,)
        Observed labels.
    classes : sequence of str or int
        Categories from lowest to highest.
    n_bins : int, default 10
        Number of equal-width probability bins.

    Returns
    -------
    dict
        ``cumulative_ece`` and ``classwise_ece`` (means over events of the
        count-weighted absolute gap), ``n_bins``, and ``rows``: one record per
        nonempty bin with its event kind, boundary, label, edges, count, mean
        prediction and observed frequency.
    """
    if not isinstance(n_bins, numbers.Integral) or isinstance(n_bins, bool) or n_bins < 1:
        raise ValueError(f"n_bins must be a positive integer; got {n_bins!r}.")
    stored = StoredPredictions(log_proba, classes)
    ranks = labels(y, stored.classes, len(stored.log_proba)).numpy()
    p = np.exp(stored.log_proba)
    cdf = np.cumsum(p, axis=1)[:, :-1]

    cumulative_rows, cumulative_gaps = [], []
    for k in range(cdf.shape[1]):
        rows, gap = _bin_events(cdf[:, k], (ranks <= k).astype(float), n_bins)
        cumulative_gaps.append(gap)
        for row in rows:
            cumulative_rows.append(
                {"kind": "cumulative", "boundary": k, "label": stored.classes[k], **row}
            )

    classwise_rows, classwise_gaps = [], []
    for j in range(p.shape[1]):
        rows, gap = _bin_events(p[:, j], (ranks == j).astype(float), n_bins)
        classwise_gaps.append(gap)
        for row in rows:
            classwise_rows.append(
                {"kind": "classwise", "boundary": j, "label": stored.classes[j], **row}
            )

    return {
        "cumulative_ece": float(np.mean(cumulative_gaps)),
        "classwise_ece": float(np.mean(classwise_gaps)),
        "n_bins": int(n_bins),
        "rows": cumulative_rows + classwise_rows,
    }
