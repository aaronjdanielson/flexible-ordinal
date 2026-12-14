"""Estimate rating probabilities and simulate the number of excellent ratings."""

from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from flexible_ordinal import LaplaceConfig, OrdinalClassifier, load, save


def main():
    torch.set_num_threads(1)
    rng = np.random.default_rng(4)
    X = rng.normal(size=(1200, 4))
    score = X[:, 0] - X[:, 1] + X[:, 2] * X[:, 3] + rng.logistic(size=len(X))
    classes = ["poor", "fair", "good", "excellent"]
    y = np.asarray(classes)[np.digitize(score, [-1.0, 0.0, 1.0])]

    # Train the encoder and select a checkpoint, then fit only the Bayesian head.
    model = OrdinalClassifier(
        classes=classes,
        head="proportional_odds",
        hidden_dims=(16, 8),
        laplace=LaplaceConfig(prior_scale=1.0),  # laplace=True uses the same prior
        random_state=7,
        epochs=300,
        patience=15,
    ).fit(X[:800], y[:800], X_val=X[800:1000], y_val=y[800:1000])
    print("Head parameters", model.posterior_.mode.numel())
    print("Maximum absolute MAP gradient", model.posterior_.gradient_norm)

    # Probability uncertainty for one row. Each draw has its own head parameters.
    rows = X[1000:1020]
    options = dict(n_draws=2000, seed=11)
    probs = model.sample_posterior_proba(rows, **options)
    mean = model.predict_posterior_proba(rows, **options)
    np.testing.assert_allclose(mean, probs.mean(axis=1))
    interval = np.quantile(probs[0, :, -1], [0.05, 0.95])
    print("First row, mean P(excellent)", round(mean[0, -1], 3))
    print("Approximate 90% credible interval", interval.round(3))

    # Each column is a joint simulation for the same 20 customers. Include
    # outcome noise as well as uncertainty about the head shared by all rows.
    draws = model.sample_posterior_predictive(rows, **options)
    counts = (draws == "excellent").sum(axis=0)
    print("Expected excellent ratings out of 20", round(mean[:, -1].sum(), 2))
    print("90% predictive interval for the count", np.quantile(counts, [0.05, 0.95]))

    with TemporaryDirectory() as directory:
        path = Path(directory) / "bayesian.pt"
        save(model.predictor_, path)
        restored = load(path)
        np.testing.assert_array_equal(restored.sample_posterior_predictive(rows, **options), draws)


if __name__ == "__main__":
    main()
