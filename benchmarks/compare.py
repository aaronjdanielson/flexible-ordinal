"""Paired comparison of heads and losses across the tabular ordinal benchmarks.

Every configuration on a given (dataset, split seed) sees identical training,
validation, and test rows, so a difference reflects the head, the loss, or the
category order rather than the split. Split, permutation, and initialization
seeds are recorded separately, and the realized splits are saved as arrays so
provenance does not depend on reproducing a seed.

Budgets are per dataset because convergence rates differ sharply by head: the
proportional-odds head needs an order of magnitude more epochs than softmax on
the small sets. A run that ends on the epoch cap rather than by early stopping
is recorded as budget-limited and must not be compared against a converged one.

This is a fixed-protocol runner, not a tuning search. Results from a handful of
seeds on one public split are an orientation table, not evidence of a ranking.

A failed fit is recorded rather than dropped: `records.json` keeps its error,
`summary.csv` counts it and flags comparisons it leaves unpaired, and the runner
exits with status 1 after writing every result.
"""

import argparse
import csv
import json
import platform
import time
from itertools import permutations as _permutations
from math import factorial
from pathlib import Path

import numpy as np
import torch

from flexible_ordinal import fit, save
from flexible_ordinal.datasets import fetch, list_datasets, stratified_split
from flexible_ordinal.evaluate import calibration

CONFIGURATIONS = [
    ("proportional_odds", "nll"),
    ("proportional_odds", "cumulative_bce"),
    ("proportional_odds", "rps"),
    ("softmax", "nll"),
    # CORN: sequential conditional factorization, no cutpoints, no shared score.
    ("continuation", "nll"),
    # ONTRAM: ordered thresholds that vary with the features (relaxes proportional
    # odds while keeping a valid CDF).
    ("cumulative", "nll"),
    # Adjacent-category logits with one shared score: the third classical family.
    ("adjacent", "nll"),
    # Log-concave, hence unimodal, category distributions for every input.
    ("log_concave", "nll"),
    # The log-concave head with one learned shape parameter: heavier-tailed unimodal.
    ("s_concave", "nll"),
    # One gate per boundary, averaged over random split orders: a sequential
    # model that does not depend on which end of the scale it starts from.
    ("interlacing", "nll"),
    # Gradient-boosted competitors on the same splits and metrics. "ordinal" is
    # the Frank-Hall decomposition into K-1 binary classifiers, which is
    # order-dependent; "multiclass" is a plain classifier and is order-invariant.
    ("gbm", "multiclass"),
    ("gbm", "ordinal"),
]

GBM_MAX_ITER = 500
GBM_PATIENCE = 5

BUDGETS = {
    # Caps are deliberately generous so that early stopping, not the cap, ends
    # the small runs: the proportional-odds head still improves past epoch 2500
    # on esl. The cap is a safety net, and any run that hits it is flagged.
    "default": (8000, 128, 500),
    "wine_white": (4000, 128, 300),
    "fireman": (600, 256, 100),
}

METRICS = ("nll", "rps", "accuracy", "rank_mae")


def library_versions():
    """Recorded with every run; a metric is only reproducible with its stack."""
    try:
        from importlib.metadata import version

        package = version("flexible-ordinal")
    except Exception:  # a plain checkout has no metadata
        package = "unknown (source checkout)"
    return {
        "flexible_ordinal": package,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "platform": platform.platform(),
    }


def category_orders(classes, n_permutations, seed):
    """The natural order first, then distinct order-destroying permutations.

    Both the identity and its reversal are excluded: reversing preserves every
    adjacency in the ordinal structure, so a reversed model is the same model
    with relabelled outputs and cannot serve as a control. That leaves K! - 2
    eligible permutations, so small K caps the request (all four for K=3).
    """
    natural = tuple(classes)
    orders = [("natural", natural)]
    if n_permutations <= 0:
        return orders
    eligible = max(0, factorial(len(natural)) - 2)
    wanted = min(n_permutations, eligible)
    if wanted == 0:
        return orders
    if eligible <= 24:  # enumerate exactly for small K
        pool = [p for p in _permutations(natural) if p not in (natural, natural[::-1])]
        chosen = [pool[i] for i in np.random.default_rng(seed).permutation(len(pool))[:wanted]]
    else:
        rng, chosen, seen = np.random.default_rng(seed), [], {natural, natural[::-1]}
        while len(chosen) < wanted:
            candidate = tuple(np.asarray(natural)[rng.permutation(len(natural))].tolist())
            if candidate not in seen:
                seen.add(candidate)
                chosen.append(candidate)
    return orders + [(f"permuted-{i}", order) for i, order in enumerate(chosen)]


def nested_training_subsets(y_train, classes, fractions, seed):
    """Nested stratified subsets of the training rows, each keeping every class."""
    rng = np.random.default_rng(seed)
    per_class = {}
    for label in classes:
        rows = np.flatnonzero(np.asarray(y_train) == label)
        rng.shuffle(rows)
        per_class[label] = rows
    subsets = {}
    for fraction in sorted(fractions):
        take = [rows[: max(1, round(fraction * len(rows)))] for rows in per_class.values()]
        subsets[fraction] = np.sort(np.concatenate(take))
    return subsets


def write_csv(path, rows):
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _run_gbm(data, rows, order, loss, seed):
    """Gradient-boosted competitor on the same split, scored by the same metrics."""
    from flexible_ordinal.gbm import fit_multiclass_gbm, fit_ordinal_gbm

    train, valid, test = rows
    builder = fit_multiclass_gbm if loss == "multiclass" else fit_ordinal_gbm
    predictor = builder(
        data.X[train],
        data.y[train],
        data.X[valid],
        data.y[valid],
        data.X[test],
        classes=order,
        max_iter=GBM_MAX_ITER,
        patience=GBM_PATIENCE,
        seed=seed,
    )
    original_columns = [list(order).index(label) for label in data.classes]
    log_p = predictor.log_proba[:, original_columns]
    return log_p, {
        # The selected ensemble size, and the largest size the validation search
        # evaluated before stopping; for Frank-Hall, the largest over thresholds.
        "best_epoch": predictor.best_iterations,
        "epochs_run": predictor.stages_run,
        # As for the neural heads: the search reached the cap without a patience
        # stop, whatever size it then selected.
        "budget_limited": predictor.stop_reason == "max_iter",
        "stop_reason": predictor.stop_reason,
        "parameters": 0,
        # Frank-Hall only: the same three fields for each threshold model.
        **({"gbm_thresholds": predictor.thresholds} if predictor.thresholds else {}),
        **{f"gbm_{k}": v for k, v in predictor.diagnostics.items()},
    }


def run_fit(data, rows, order, head, loss, seed, budget, directory):
    """Fit one configuration and write its complete artifact set."""
    train, valid, test = rows
    epochs, batch_size, patience = budget
    directory.mkdir(parents=True, exist_ok=False)  # never overwrite a prior run
    started = time.time()
    if head == "gbm":
        log_p, extra = _run_gbm(data, rows, order, loss, seed)
        from flexible_ordinal.evaluate import score_predictions
        from flexible_ordinal.gbm import STAGE

        finite = np.isfinite(
            log_p[np.arange(len(log_p)), [list(data.classes).index(v) for v in data.y[test]]]
        ).all()
        metrics = (
            score_predictions(log_p, data.y[test], data.classes)
            if finite
            else {
                "nll": float("inf"),
                **{
                    k: v
                    for k, v in score_predictions(
                        np.log(np.clip(np.exp(log_p), 1e-300, None)), data.y[test], data.classes
                    ).items()
                    if k != "nll"
                },
            }
        )
        bins = calibration(np.log(np.clip(np.exp(log_p), 1e-300, None)), data.y[test], data.classes)
        np.savez(
            directory / "test_predictions.npz",
            log_proba=log_p,
            y=np.asarray(data.y[test]),
            classes=np.asarray(data.classes),
            rows=test,
        )
        np.savez(directory / "rows.npz", train=train, valid=valid, test=test)
        write_csv(directory / "calibration.csv", bins["rows"])
        record = {
            "dataset": data.name,
            "head": head,
            "loss": loss,
            "init_seed": seed,
            "order_name": directory.parent.parent.name,
            "order": list(order),
            "fraction": float(directory.parent.parent.parent.name.split("-")[1]),
            "n_train": len(train),
            "seconds": round(time.time() - started, 2),
            **extra,
            **{k: metrics[k] for k in METRICS},
            "cumulative_ece": bins["cumulative_ece"],
            "classwise_ece": bins["classwise_ece"],
        }
        (directory / "run.json").write_text(
            json.dumps(
                {
                    **record,
                    "budget": {"max_iter": GBM_MAX_ITER, "patience": GBM_PATIENCE, "stage": STAGE},
                    "original_classes": list(data.classes),
                    "versions": library_versions(),
                },
                indent=2,
                default=str,
            )
        )
        return record
    result = fit(
        data.X[train],
        data.y[train],
        data.X[valid],
        data.y[valid],
        classes=order,
        head=head,
        loss=loss,
        hidden_dims=(32, 32),
        epochs=epochs,
        batch_size=batch_size,
        patience=patience,
        seed=seed,
    )
    # Columns follow the fitted (possibly permuted) order; map back to the
    # original order before any scoring, so metrics are comparable across orders.
    fitted_log_p = result.predictor.predict_log_proba(data.X[test])
    original_columns = [list(order).index(label) for label in data.classes]
    log_p = fitted_log_p[:, original_columns]

    from flexible_ordinal.evaluate import score_predictions

    metrics = score_predictions(log_p, data.y[test], data.classes)
    bins = calibration(log_p, data.y[test], data.classes)

    save(result.predictor, directory / "model.pt")
    write_csv(directory / "history.csv", result.history)
    write_csv(directory / "calibration.csv", bins["rows"])
    np.savez(
        directory / "test_predictions.npz",
        log_proba=log_p,
        y=np.asarray(data.y[test]),
        classes=np.asarray(data.classes),
        rows=test,
    )
    np.savez(directory / "rows.npz", train=train, valid=valid, test=test)

    record = {
        "dataset": data.name,
        "head": head,
        "loss": loss,
        "init_seed": seed,
        "order_name": directory.parent.parent.name,
        "order": list(order),
        "fraction": float(directory.parent.parent.parent.name.split("-")[1]),
        "n_train": len(train),
        "best_epoch": result.best_epoch,
        "epochs_run": result.epochs_run,
        # Early stopping never fired: the budget bound the run, not convergence.
        # (stop_reason also separates a patience stop on the final allowed epoch.)
        "budget_limited": result.stop_reason == "max_epochs",
        "stop_reason": result.stop_reason,
        "parameters": sum(p.numel() for p in result.predictor.model.parameters()),
        "seconds": round(time.time() - started, 2),
        **{key: metrics[key] for key in METRICS},
        "cumulative_ece": bins["cumulative_ece"],
        "classwise_ece": bins["classwise_ece"],
    }
    (directory / "run.json").write_text(
        json.dumps(
            {
                **record,
                "budget": {"epochs": epochs, "batch_size": batch_size, "patience": patience},
                "original_classes": list(data.classes),
                "versions": library_versions(),
            },
            indent=2,
            default=str,
        )
    )
    return record


def aggregate(records):
    """Average over permutations within a dataset first, then over seeds.

    Collapsing permutations first is what the benchmark design requires: the
    permuted fits of one dataset are repeated measurements of that dataset, not
    independent replicates, and averaging them last would overstate precision.

    Failed fits (records with an "error") contribute no metrics, but they stay
    visible: `n_failed` counts them, a configuration whose every fit failed still
    gets a row with NaN metrics, and `incomplete_pairs` marks every row of a block
    (one dataset, training fraction, and order kind) in which some configuration
    lacks a result for an (order, seed) cell that another one has. Rows of such a
    block are averaged over different cells, so they are not a paired comparison.
    """
    done = [r for r in records if "nll" in r]
    failed = [r for r in records if "error" in r]

    def kind_of(record):
        return "natural" if record["order_name"] == "natural" else "permuted"

    blocks = {}
    for record in records:
        blocks.setdefault((record["dataset"], record["fraction"], kind_of(record)), []).append(
            record
        )
    incomplete = set()
    for block, members in blocks.items():
        configurations = {(r["head"], r["loss"]) for r in members}
        cells = {(r["order_name"], r["init_seed"]) for r in members}
        results = {(r["head"], r["loss"], r["order_name"], r["init_seed"]) for r in members}
        results -= {(r["head"], r["loss"], r["order_name"], r["init_seed"]) for r in failed}
        if any((*c, *cell) not in results for c in configurations for cell in cells):
            incomplete.add(block)

    summary = []
    keys = {(r["dataset"], r["fraction"], r["head"], r["loss"]) for r in records}
    for dataset, fraction, head, loss in sorted(keys):
        key = (dataset, fraction, head, loss)
        group = [r for r in done if (r["dataset"], r["fraction"], r["head"], r["loss"]) == key]
        errors = [r for r in failed if (r["dataset"], r["fraction"], r["head"], r["loss"]) == key]
        for kind in ("natural", "permuted"):
            subset = [r for r in group if kind_of(r) == kind]
            n_failed = sum(kind_of(r) == kind for r in errors)
            if not subset and not n_failed:
                continue
            per_seed = {}
            for record in subset:  # collapse permutations within a seed
                per_seed.setdefault(record["init_seed"], []).append(record)
            seed_means = {
                metric: [float(np.mean([r[metric] for r in rows])) for rows in per_seed.values()]
                for metric in (*METRICS, "cumulative_ece", "classwise_ece")
            }
            row = {
                "dataset": dataset,
                "fraction": fraction,
                "head": head,
                "loss": loss,
                "order": kind,
                "n_seeds": len(per_seed),
                "n_fits": len(subset),
                "n_failed": n_failed,
                "incomplete_pairs": (dataset, fraction, kind) in incomplete,
                "budget_limited": any(r["budget_limited"] for r in subset),
            }
            for metric, values in seed_means.items():
                finite = [v for v in values if np.isfinite(v)]
                # An infinite score is a real result (a zero-probability observed
                # category), so it is reported rather than dropped; the spread is
                # only defined over the finite runs. No values: every fit failed.
                if not values:
                    row[f"{metric}_mean"] = float("nan")
                elif len(finite) == len(values):
                    row[f"{metric}_mean"] = float(np.mean(values))
                else:
                    row[f"{metric}_mean"] = float("inf")
                row[f"{metric}_sd"] = float(np.std(finite, ddof=0)) if finite else float("nan")
                row[f"{metric}_n_infinite"] = len(values) - len(finite)
            summary.append(row)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="*", default=list_datasets())
    parser.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    parser.add_argument("--split-seed", type=int, default=0)
    parser.add_argument(
        "--permutations",
        type=int,
        default=0,
        help="order-destroying permutations in addition to natural",
    )
    parser.add_argument(
        "--fractions",
        type=float,
        nargs="*",
        default=[1.0],
        help="nested training-set fractions for learning curves",
    )
    parser.add_argument(
        "--models", nargs="*", default=None, help="subset as head/loss, e.g. proportional_odds/nll"
    )
    parser.add_argument("--output", type=Path, default=Path("artifacts/comparison"))
    args = parser.parse_args()
    torch.set_num_threads(1)

    configurations = CONFIGURATIONS
    if args.models:
        wanted = {tuple(m.split("/")) for m in args.models}
        configurations = [c for c in CONFIGURATIONS if c in wanted]
        if not configurations:
            raise SystemExit(f"No configurations matched {args.models}.")

    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    for name in args.datasets:
        data = fetch(name)
        budget = BUDGETS.get(name, BUDGETS["default"])
        root = args.output / name
        try:  # never overwrite a dataset
            root.mkdir(parents=True, exist_ok=False)
        except FileExistsError:
            raise SystemExit(
                f"{root} already exists. Results are never overwritten; use a new "
                "--output directory so the earlier experiment stays intact."
            ) from None
        split = stratified_split(data.y, data.classes, seed=args.split_seed)
        train, valid, test = split
        np.savez(root / "splits.npz", train=train, valid=valid, test=test)
        orders = category_orders(data.classes, args.permutations, args.split_seed)
        subsets = nested_training_subsets(
            data.y[train],
            data.classes,
            args.fractions,
            args.split_seed,
        )
        (root / "dataset.json").write_text(
            json.dumps(
                {
                    "name": data.name,
                    "classes": list(data.classes),
                    "frequencies": {str(k): v for k, v in data.frequencies.items()},
                    "source": data.source,
                    "citation": data.citation,
                    "split_seed": args.split_seed,
                    "budget": budget,
                    "orders": {n: list(o) for n, o in orders},
                    "split_sizes": [len(train), len(valid), len(test)],
                    "versions": library_versions(),
                },
                indent=2,
                default=str,
            )
        )
        print(
            f"\n{name}: rows={len(data.X)} K={len(data.classes)} budget={budget} "
            f"orders={len(orders)} fractions={sorted(subsets)}",
            flush=True,
        )

        for fraction, subset in subsets.items():
            # Subsets index into the training rows, so scaling is refit on exactly
            # the rows used; validation and test stay fixed.
            rows = (train[subset], valid, test)
            for order_name, order in orders:
                for seed in args.seeds:
                    for head, loss in configurations:
                        directory = (
                            root
                            / f"fraction-{fraction}"
                            / order_name
                            / f"seed-{seed}"
                            / f"{head}-{loss}"
                        )
                        try:
                            record = run_fit(data, rows, order, head, loss, seed, budget, directory)
                        except Exception as error:  # record, never drop
                            records.append(
                                {
                                    "dataset": name,
                                    "head": head,
                                    "loss": loss,
                                    "init_seed": seed,
                                    "order_name": order_name,
                                    "fraction": fraction,
                                    "error": f"{type(error).__name__}: {error}",
                                }
                            )
                            print(
                                f"  FAILED {head}/{loss} {order_name} seed={seed}: {error}",
                                flush=True,
                            )
                            continue
                        records.append(record)
                        print(
                            f"  f={fraction} {order_name:11s} seed={seed} "
                            f"{head:18s} {loss:15s} nll={record['nll']:.4f} "
                            f"ece={record['cumulative_ece']:.4f} "
                            f"({record['seconds']}s)"
                            + ("  BUDGET-LIMITED" if record["budget_limited"] else ""),
                            flush=True,
                        )
            write_csv(args.output / "summary.csv", aggregate(records))

    (args.output / "records.json").write_text(json.dumps(records, indent=2, default=str))
    summary = aggregate(records)
    write_csv(args.output / "summary.csv", summary)
    failures = [r for r in records if "error" in r]
    print(
        f"\n{len(records) - len(failures)} fits, {len(failures)} failed. "
        f"Wrote {args.output}/records.json, summary.csv, and per-fit artifacts."
    )
    if any(r.get("budget_limited") for r in records):
        print(
            "WARNING: some fits ended on the epoch or iteration cap rather than by "
            "early stopping. Comparing a budget-limited fit against a converged one "
            "measures the budget, not the model."
        )
    if failures:
        # Exit nonzero so automated callers cannot mistake a partial run for a
        # complete one; every result, including the errors, is already written.
        print(
            f"ERROR: {len(failures)} fit(s) failed. See the 'error' entries in "
            "records.json and the n_failed and incomplete_pairs columns of summary.csv."
        )
        raise SystemExit(1)


if __name__ == "__main__":
    main()
