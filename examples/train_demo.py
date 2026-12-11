"""Run a reproducible train/validation/test example and save a prediction artifact."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from flexible_ordinal import evaluate, fit, load, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("artifacts/demo"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    rng = np.random.default_rng(42)
    X = rng.normal(size=(2400, 4)).astype(np.float32)
    score = 1.0 + 1.5 * X[:, 0] + np.sin(X[:, 1]) - 0.8 * X[:, 2] * X[:, 3]
    latent = score + rng.logistic(size=len(X))
    classes = ("poor", "fair", "good", "excellent")
    y = np.asarray(classes)[np.searchsorted([0.0, 1.0, 2.0], latent)]

    # Rows are independent and randomly generated here. Real grouped/temporal data
    # need group/time-aware splits created before this call.
    result = fit(
        X[:1600],
        y[:1600],
        X[1600:2000],
        y[1600:2000],
        classes=classes,
        hidden_dims=(32, 32),
        epochs=120,
        patience=15,
        seed=7,
    )
    predictor = result.predictor
    metrics = evaluate(predictor, X[2000:], y[2000:])
    save(predictor, args.output / "model.pt")
    restored = load(args.output / "model.pt")
    np.testing.assert_array_equal(
        restored.predict_proba(X[2000:]),
        predictor.predict_proba(X[2000:]),
    )
    with (args.output / "history.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(result.history[0]))
        writer.writeheader()
        writer.writerows(result.history)
    summary = {
        "seed": 7,
        "best_epoch": result.best_epoch,
        "epochs_run": result.epochs_run,
        "stop_reason": result.stop_reason,
        "test": metrics,
    }
    with (args.output / "metrics.json").open("w") as handle:
        json.dump(summary, handle, indent=2)
    print(json.dumps(summary, indent=2))
    print("Mode predictions:", restored.predict(X[2000:2005]).tolist())
    print("Conditional draws:", restored.sample(X[2000:2005], seed=9).ravel().tolist())


if __name__ == "__main__":
    main()
