"""Batch predictions and conditional outcome draws in the original label order."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import torch
from numpy.typing import ArrayLike

from .categorical import CategoryEncoder
from .data import Label, class_order, features, labels, weights
from .heads import assert_normalized
from .laplace import HeadPosterior, LaplaceConfig, _PackedHead, fit_head
from .mlp import checked_integer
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

    Every prediction method accepts the original training feature columns in
    the same order, including any raw categorical labels. Probability columns
    follow `classes`, lowest category first.

    Attributes
    ----------
    model : OrdinalModel
        The fitted network, including its stored feature scaling.
    classes : tuple
        Category labels from lowest to highest.
    categories : CategoryEncoder or None
        Input column order for named gates and training vocabularies for embeddings.
    posterior : HeadPosterior or None
        Optional conditional Laplace approximation for the selected head.
    """

    model: OrdinalModel
    classes: tuple[Label, ...]
    categories: CategoryEncoder | None = None
    posterior: HeadPosterior | None = None

    def __post_init__(self) -> None:
        self.classes = class_order(self.classes)
        if self.posterior is not None:
            self.posterior.check_head(self.model.head)
        if self.categories is not None and (
            self.categories.n_features != self.model.n_features
            or self.categories.embeddings != self.model.embeddings
        ):
            raise ValueError("Categorical vocabularies must match the model's embedding tables.")
        if len(self.classes) != self.model.n_classes:
            raise ValueError("The class order must match the model's number of categories.")

    def _inputs(self, X: ArrayLike, batch_size: int) -> torch.Tensor:
        checked_integer(batch_size, "batch_size")
        return (
            self.categories.transform(X)
            if self.categories is not None
            else features(X, self.model.n_features)
        )

    @torch.inference_mode()
    def predict_log_proba(self, X: ArrayLike, batch_size: int = 1024) -> np.ndarray:
        """Category log probabilities, shape (rows, K); columns follow `classes`."""
        X = self._inputs(X, batch_size)
        device = next(self.model.parameters()).device
        self.model.eval()
        # Move device but keep float64: the model casts after standardizing.
        batches = [self.model(batch.to(device)).cpu() for batch in X.split(batch_size)]
        result = torch.cat(batches)
        if not torch.isfinite(result).all():
            raise FloatingPointError("Model produced nonfinite log probabilities.")
        assert_normalized(result)
        return result.double().numpy()

    def predict_proba(self, X: ArrayLike, batch_size: int = 1024) -> np.ndarray:
        """Conditional category probabilities for the fitted parameters, shape (rows, K)."""
        return np.exp(self.predict_log_proba(X, batch_size))

    def predict_cdf(self, X: ArrayLike, batch_size: int = 1024) -> np.ndarray:
        """P(Y <= classes[r]) for r=0,...,K-2, shape (rows, K-1); omits the constant 1."""
        return np.cumsum(self.predict_proba(X, batch_size), axis=1)[:, :-1]

    def predict(
        self,
        X: ArrayLike,
        rule: Literal["mode", "median"] = "mode",
        batch_size: int = 1024,
    ) -> np.ndarray:
        """Predicted labels. The mode minimizes 0-1 loss; the median, absolute rank error."""
        if rule not in ("mode", "median"):
            raise ValueError("rule must be 'mode' or 'median'.")
        p = self.predict_proba(X, batch_size)
        ranks = p.argmax(axis=1) if rule == "mode" else median_ranks(p)
        return np.asarray(self.classes)[ranks]

    def predict_expected(
        self,
        X: ArrayLike,
        scores: ArrayLike | None = None,
        batch_size: int = 1024,
    ) -> np.ndarray:
        """Expected value of numeric category scores, shape (rows,).

        Returns ``sum_k p_k(x) * scores[k]``, for example the expected rating on
        a 1-5 scale. Unlike the other methods, this one gives the categories
        numeric values: `scores`, one finite number per class in `classes` order,
        or the labels themselves when they are integers. The result is generally
        not one of the categories; use `predict` for a label.
        """
        if scores is None:
            if not all(isinstance(label, int) for label in self.classes):
                raise ValueError(
                    "String labels have no numeric values; pass scores, one number per class."
                )
            values = np.asarray(self.classes, dtype=np.float64)
        else:
            values = np.asarray(scores, dtype=np.float64)
            if values.shape != (len(self.classes),) or not np.isfinite(values).all():
                raise ValueError(
                    f"scores must be {len(self.classes)} finite numbers, one per class."
                )
        return self.predict_proba(X, batch_size) @ values

    def sample(
        self,
        X: ArrayLike,
        n_draws: int = 1,
        seed: int | None = None,
        batch_size: int = 1024,
    ) -> np.ndarray:
        """Return (rows, n_draws) outcome draws; these are not posterior draws.

        Draws come from the predicted conditional distribution at the fitted
        parameters, so they reflect outcome noise only, not parameter uncertainty.
        `sample_posterior_predictive` also samples the head parameters.
        """
        if n_draws < 1:
            raise ValueError("n_draws must be positive.")
        p = self.predict_proba(X, batch_size).astype(float)
        p = p / p.sum(axis=1, keepdims=True)
        rng = np.random.default_rng(seed)
        ranks = np.stack([rng.choice(len(row), size=n_draws, p=row) for row in p])
        return np.asarray(self.classes)[ranks]

    @torch.no_grad()
    def _encode(self, inputs: torch.Tensor) -> torch.Tensor:
        self.model.eval()
        device = next(self.model.parameters()).device
        return self.model.shared_features(inputs.to(device)).detach().cpu().double()

    def fit_laplace(
        self,
        X: ArrayLike,
        y: ArrayLike,
        *,
        sample_weight: ArrayLike | None = None,
        config: LaplaceConfig | None = None,
        batch_size: int = 1024,
    ) -> HeadPosterior:
        """Fit and attach a conditional Laplace approximation using only the supplied rows.

        Pass the original training rows and their weights. The encoder, preprocessing,
        point head and ordinary prediction methods are unchanged. Repeating this call
        replaces the approximation, starting again from the point head.
        """
        if config is None:
            config = LaplaceConfig()
        if not isinstance(config, LaplaceConfig):
            raise TypeError("config must be a LaplaceConfig.")
        inputs = self._inputs(X, batch_size)
        ranks = labels(y, self.classes, len(inputs))
        w = None if sample_weight is None else weights(sample_weight, len(inputs))
        z = torch.cat([self._encode(batch) for batch in inputs.split(batch_size)])
        self.posterior = fit_head(self.model.head, z, ranks, w, config)
        return self.posterior

    def sample_posterior_predictive(
        self, X: ArrayLike, n_draws: int = 1000, seed: int | None = None, batch_size: int = 1024
    ) -> np.ndarray:
        """Sample labels, shape (rows, draws), with one head per column shared across rows."""
        return self._posterior_predictions(X, n_draws, seed, batch_size, "labels")

    def sample_posterior_proba(
        self, X: ArrayLike, n_draws: int = 1000, seed: int | None = None, batch_size: int = 1024
    ) -> np.ndarray:
        """Class probability vectors for each head draw, shape (rows, draws, classes)."""
        return self._posterior_predictions(X, n_draws, seed, batch_size, "probabilities")

    def predict_posterior_proba(
        self, X: ArrayLike, n_draws: int = 1000, seed: int | None = None, batch_size: int = 1024
    ) -> np.ndarray:
        """Monte Carlo posterior predictive probabilities, shape (rows, classes).

        The average of `sample_posterior_proba` over draws: it varies with `seed`
        and its error shrinks as `n_draws` grows.
        """
        return self._posterior_predictions(X, n_draws, seed, batch_size, "mean")

    @torch.inference_mode()
    def _posterior_predictions(
        self,
        X: ArrayLike,
        n_draws: int,
        seed: int | None,
        batch_size: int,
        kind: Literal["labels", "probabilities", "mean"],
    ) -> np.ndarray:
        if self.posterior is None:
            raise ValueError("No head posterior. Fit with laplace=True or call fit_laplace first.")
        self.posterior.check_head(self.model.head)
        inputs = self._inputs(X, batch_size)
        # One draw denotes one model for the entire dataset, even across row batches.
        parameters = self.posterior.sample_parameters(n_draws, seed)
        packed = _PackedHead(self.model.head)
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(1,)))
        n, k = len(inputs), len(self.classes)
        if kind == "labels":
            result = np.empty((n, n_draws), dtype=np.int64)
        elif kind == "mean":
            result = np.zeros((n, k), dtype=np.float64)
        else:
            result = np.empty((n, n_draws, k), dtype=np.float64)
        for start in range(0, n, batch_size):
            rows = slice(start, start + batch_size)
            z = self._encode(inputs[rows])
            if kind == "labels":
                uniforms = rng.random((len(z), n_draws))
            # Keep temporary probability tensors bounded even for many classes.
            block = max(1, min(128, 500_000 // (len(z) * k)))
            for first in range(0, n_draws, block):
                draws = slice(first, first + block)
                prob = packed.probabilities(parameters[draws], z).numpy()
                if kind == "mean":
                    result[rows] += prob.sum(axis=1)
                elif kind == "labels":
                    cdf = np.cumsum(prob[:, :, :-1], axis=2)
                    result[rows, draws] = (uniforms[:, draws, None] >= cdf).sum(axis=2)
                else:
                    result[rows, draws] = prob
        if kind == "labels":
            return np.asarray(self.classes)[result]
        if kind == "mean":
            return result / n_draws
        return result
