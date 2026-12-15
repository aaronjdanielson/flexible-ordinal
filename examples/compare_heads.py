"""Fit every probability head on one split, compare them on test rows, and check calibration.

By default this downloads the ESL benchmark (488 rows, 9 ordered categories) on
first use, verifies its checksum and caches it. --dataset names another bundled
benchmark, and --dataset simulated runs offline on simulated rows.
"""

import argparse

import numpy as np
import torch

from flexible_ordinal import calibration, evaluate, select_head
from flexible_ordinal.datasets import fetch, list_datasets, stratified_split


def simulated(rng, n=1500):
    """Five ordered categories whose spread, not only their location, depends on x."""
    X = rng.normal(size=(n, 4))
    location = 1.2 * X[:, 0] - 0.8 * X[:, 1]
    scale = np.exp(0.6 * X[:, 2])  # input-dependent spread breaks proportional odds
    latent = location + scale * rng.logistic(size=n)
    classes = [1, 2, 3, 4, 5]
    y = np.asarray(classes)[np.digitize(latent, [-2.0, -0.7, 0.7, 2.0])]
    return X, y, classes


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--dataset", default="esl", choices=["simulated", *list_datasets()])
    parser.add_argument("--epochs", type=int, default=3000)
    parser.add_argument("--patience", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)

    if args.dataset == "simulated":
        X, y, classes = simulated(np.random.default_rng(args.seed))
    else:
        data = fetch(args.dataset)
        X, y, classes = data.X, data.y, data.classes
    train, valid, test = stratified_split(y, classes, seed=args.seed)
    print(
        f"{args.dataset}: {len(classes)} categories; {len(train)} training, "
        f"{len(valid)} validation and {len(test)} test rows\n"
    )

    # Every head sees the same rows, seed and budget, so differences come from the
    # probability model. The validation rows stop each fit and choose the winner.
    selection = select_head(
        X[train],
        y[train],
        X[valid],
        y[valid],
        classes=classes,
        epochs=args.epochs,
        patience=args.patience,
        seed=args.seed,
    )

    print(
        f"{'head':19s}{'valid NLL':>10s}{'test NLL':>10s}{'RPS':>8s}{'accuracy':>10s}"
        f"{'rank MAE':>10s}{'cum. ECE':>10s}{'epoch':>7s}  stopped by"
    )
    for head, result in selection.results.items():
        metrics = evaluate(result.predictor, X[test], y[test])
        log_p = result.predictor.predict_log_proba(X[test])
        ece = calibration(log_p, y[test], classes)["cumulative_ece"]
        marker = "*" if head == selection.head else " "
        print(
            f"{marker}{head:18s}{selection.scores[head]:10.4f}{metrics['nll']:10.4f}"
            f"{metrics['rps']:8.4f}{metrics['accuracy']:10.3f}{metrics['rank_mae']:10.3f}"
            f"{ece:10.4f}{result.best_epoch:7d}  {result.stop_reason}"
        )
    print(
        f"\n* {selection.head} has the lowest validation NLL. That score is optimistic,"
        "\n  because the same rows chose it; judge the heads by the test columns."
        "\n  A fit stopped by max_epochs was still improving; raise --epochs for it."
    )

    # Reliability of the selected head for one cumulative event, P(Y <= label).
    predictor = selection.predictor
    table = calibration(predictor.predict_log_proba(X[test]), y[test], classes, n_bins=5)
    boundary = len(classes) // 2 - 1
    rows = [r for r in table["rows"] if r["kind"] == "cumulative" and r["boundary"] == boundary]
    print(f"\nCalibration of P(Y <= {classes[boundary]!r}) on the test rows:")
    print(f"{'bin':>12s}{'rows':>6s}{'predicted':>11s}{'observed':>10s}")
    for r in rows:
        span = f"{r['bin_left']:.1f}-{r['bin_right']:.1f}"
        print(
            f"{span:>12s}{r['count']:6d}{r['mean_predicted']:11.3f}{r['observed_frequency']:10.3f}"
        )

    # The selected predictor answers the usual questions for new rows.
    new_rows = X[test[:2]]
    print("\nProbabilities:", predictor.predict_proba(new_rows).round(3), sep="\n")
    print("P(Y <= category), for every category but the highest:")
    print(predictor.predict_cdf(new_rows).round(3))
    print("Median category:", predictor.predict(new_rows, rule="median"))


if __name__ == "__main__":
    main()
