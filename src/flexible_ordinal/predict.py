"""Batch predictions and conditional outcome draws in the original label order."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from numpy.typing import ArrayLike

from .data import Label, class_order, features
from .heads import assert_normalized
from .model import OrdinalModel


def median_ranks(p: np.ndarray) -> np.ndarray:
    """Zero-based rank of each row's conditional median, from (rows, K) probabilities.

    The median is the smallest rank r with P(Y <= r) >= 1/2; it minimizes the
    expected absolute rank error.
    """
    return (np.cumsum(p, axis=1)[:, :-1] < 0.5).sum(axis=1)


@dataclass
class Predictor:
    """A fitted model paired with its category order; the object `fit` returns.

    Every prediction method accepts a finite numeric matrix with the training
    feature columns, in the same order, and runs on CPU. Probability columns
    follow `classes`, lowest category first.

    Attributes
    ----------
    model : OrdinalModel
        The fitted network, including its stored feature scaling.
    classes : tuple
        Category labels from lowest to highest.
    """

    model: OrdinalModel
    classes: tuple[Label, ...]

    def __post_init__(self) -> None:
        self.classes = class_order(self.classes)
        if len(self.classes) != self.model.n_classes:
            raise ValueError("The class order must match the model's number of categories.")

    @torch.inference_mode()
    def predict_log_proba(self, X: ArrayLike, batch_size: int = 1024) -> np.ndarray:
        """Category log probabilities, shape (rows, K); columns follow `classes`."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive.")
        X = features(X, self.model.n_features)
        device = next(self.model.parameters()).device
        self.model.eval()
        # Move device but keep float64: the model casts after standardizing.
        batches = [self.model(batch.to(device)).cpu() for batch in X.split(batch_size)]
        result = torch.cat(batches)
        if not torch.isfinite(result).all():
            raise FloatingPointError("Model produced nonfinite log probabilities.")
        assert_normalized(result)
        return result.double().numpy()

    def predict_proba(self, X: ArrayLike) -> np.ndarray:
        """Conditional category probabilities for the fitted parameters, shape (rows, K)."""
        return np.exp(self.predict_log_proba(X))

    def predict_cdf(self, X: ArrayLike) -> np.ndarray:
        """P(Y <= classes[r]) for r=0,...,K-2, shape (rows, K-1); omits the constant 1."""
        return np.cumsum(self.predict_proba(X), axis=1)[:, :-1]

    def predict(self, X: ArrayLike, rule: Literal["mode", "median"] = "mode") -> np.ndarray:
        """Predicted labels. The mode minimizes 0-1 loss; the median, absolute rank error."""
        p = self.predict_proba(X)
        if rule == "mode":
            ranks = p.argmax(axis=1)
        elif rule == "median":
            ranks = median_ranks(p)
        else:
            raise ValueError("rule must be 'mode' or 'median'.")
        return np.asarray(self.classes)[ranks]

    def sample(self, X: ArrayLike, n_draws: int = 1, seed: int | None = None) -> np.ndarray:
        """Return (rows, n_draws) outcome draws; these are not posterior draws.

        Draws come from the predicted conditional distribution at the fitted
        parameters, so they reflect outcome noise only, not parameter uncertainty.
        """
        if n_draws < 1:
            raise ValueError("n_draws must be positive.")
        p = self.predict_proba(X).astype(float)
        p = p / p.sum(axis=1, keepdims=True)
        rng = np.random.default_rng(seed)
        ranks = np.stack([rng.choice(len(row), size=n_draws, p=row) for row in p])
        return np.asarray(self.classes)[ranks]
