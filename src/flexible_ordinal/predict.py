"""Batch predictions and conditional outcome draws in the original label order."""

from dataclasses import dataclass

import numpy as np
import torch

from .data import class_order, features
from .heads import assert_normalized
from .model import OrdinalModel


@dataclass
class Predictor:
    model: OrdinalModel
    classes: tuple

    def __post_init__(self):
        self.classes = class_order(self.classes)
        if len(self.classes) != self.model.n_classes:
            raise ValueError("The class order must match the model's number of categories.")

    @torch.inference_mode()
    def predict_log_proba(self, X, batch_size=1024):
        """Return shape (rows, K); columns follow self.classes."""
        if batch_size < 1:
            raise ValueError("batch_size must be positive.")
        X = features(X, self.model.n_features)
        device = next(self.model.parameters()).device
        self.model.eval()
        # Move device but keep float64: the model casts after standardizing.
        batches = [
            self.model(batch.to(device)).cpu()
            for batch in X.split(batch_size)
        ]
        result = torch.cat(batches)
        if not torch.isfinite(result).all():
            raise FloatingPointError("Model produced nonfinite log probabilities.")
        assert_normalized(result)
        return result.double().numpy()

    def predict_proba(self, X):
        """Conditional category probabilities for the fitted parameters."""
        return np.exp(self.predict_log_proba(X))

    def predict_cdf(self, X):
        """P(Y <= classes[r]) for r=0,...,K-2; omit the constant final column."""
        return np.cumsum(self.predict_proba(X), axis=1)[:, :-1]

    def predict(self, X, rule="mode"):
        """Mode minimizes 0-1 loss; median minimizes absolute class-rank error."""
        p = self.predict_proba(X)
        if rule == "mode":
            ranks = p.argmax(axis=1)
        elif rule == "median":
            ranks = (np.cumsum(p, axis=1)[:, :-1] < 0.5).sum(axis=1)
        else:
            raise ValueError("rule must be 'mode' or 'median'.")
        return np.asarray(self.classes)[ranks]

    def sample(self, X, n_draws=1, seed=None):
        """Return (rows, n_draws) outcome draws; these are not posterior draws."""
        if n_draws < 1:
            raise ValueError("n_draws must be positive.")
        p = self.predict_proba(X).astype(float)
        p = p / p.sum(axis=1, keepdims=True)
        rng = np.random.default_rng(seed)
        ranks = np.stack([rng.choice(len(row), size=n_draws, p=row) for row in p])
        return np.asarray(self.classes)[ranks]
