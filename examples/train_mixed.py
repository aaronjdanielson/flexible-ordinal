"""Predict ordinal ratings from numeric inputs, store names and product IDs."""

import tempfile
from pathlib import Path

import numpy as np
import torch

from flexible_ordinal import OrdinalClassifier, evaluate, load, save


def main():
    torch.set_num_threads(1)
    rng = np.random.default_rng(42)
    n = 1600
    price = rng.uniform(5, 50, n)
    wait = rng.exponential(4, n)
    store = rng.choice(["north", "south", "west"], n)
    product = rng.choice([101, 302, 709, 932], n)

    # Keep the numeric columns and integer IDs intact alongside the strings.
    X = np.column_stack((price.astype(object), wait, store, product))
    quality = 1.5 - 0.04 * price - 0.2 * wait + (store == "west") + (product == 709)
    y = 1 + np.digitize(quality + rng.logistic(size=n), [-1.5, -0.5, 0.5, 1.5])

    model = OrdinalClassifier(
        classes=[1, 2, 3, 4, 5],
        hidden_dims=64,
        n_layers=3,
        normalization="layernorm",
        activation="gelu",
        dropout=0.15,
        residual=True,  # project the 9 encoded inputs to 64, then use identity shortcuts
        categorical_features={2: 4, 3: 3},  # store and product embedding widths
        feature_gates=[0, 2],  # one gate for price, one for the entire store vector
        epochs=60,
        patience=10,
        random_state=7,
    )
    model.fit(X[:1000], y[:1000], X_val=X[1000:1300], y_val=y[1000:1300])
    metrics = evaluate(model.predictor_, X[1300:], y[1300:])
    print(f"Test NLL at epoch {model.best_epoch_}: {metrics['nll']:.3f}")

    # The new store gets a zero vector. The product still uses its learned embedding.
    rows = [[20.0, 3.0, "west", 709], [20.0, 3.0, "new_store", 709]]
    probabilities = model.predict_proba(rows)
    print("Rating order", model.classes_)
    print("Known store", probabilities[0].round(3))
    print("New store  ", probabilities[1].round(3))

    # The checkpoint includes the learned vocabularies and accepts raw inputs.
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "ratings.pt"
        save(model.predictor_, path)
        np.testing.assert_array_equal(load(path).predict_proba(rows), probabilities)


if __name__ == "__main__":
    main()
