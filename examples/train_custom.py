"""Train an ordinal classifier with a custom PyTorch encoder and sample ratings."""

import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn

from flexible_ordinal import OrdinalClassifier, evaluate, load, save


class GatedEncoder(nn.Module):
    """A learned gate for each hidden unit, conditional on the input row."""

    def __init__(self, in_features):
        super().__init__()
        self.project = nn.Linear(in_features, 32)
        self.normalize = nn.LayerNorm(16)

    def forward(self, x):
        values, logits = self.project(x).chunk(2, dim=1)
        return self.normalize(values * logits.sigmoid())


def main():
    torch.set_num_threads(1)
    torch.manual_seed(7)
    rng = np.random.default_rng(7)
    X = rng.normal(size=(1200, 4))
    score = X[:, 0] - X[:, 1] + X[:, 2] * X[:, 3] + rng.logistic(size=len(X))
    classes = ["poor", "fair", "good", "excellent"]
    y = np.asarray(classes)[np.digitize(score, [-1, 0, 1])]

    # Pass an existing module, or use encoder=GatedEncoder as a width-aware factory.
    template = GatedEncoder(X.shape[1])
    model = OrdinalClassifier(
        encoder=template,
        classes=classes,
        head=["proportional_odds", "continuation"],
        random_state=7,
        epochs=200,
        patience=12,
    ).fit(X[:800], y[:800], X_val=X[800:1000], y_val=y[800:1000])
    print("Selected head", model.head_)
    print("Test NLL", round(evaluate(model, X[1000:], y[1000:])["nll"], 3))

    rows = X[1000:1003]
    print("Rating probabilities", model.predict_proba(rows).round(3))
    # One conditional outcome per draw, with fitted network weights held fixed.
    draws = model.sample(rows, n_draws=5, seed=13)
    print("Five ratings per row", draws)

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "ratings.pt"
        save(model.predictor_, path)
        restored = load(path, encoder=template)
        np.testing.assert_array_equal(restored.predict_proba(rows), model.predict_proba(rows))
        np.testing.assert_array_equal(restored.sample(rows, n_draws=5, seed=13), draws)


if __name__ == "__main__":
    main()
