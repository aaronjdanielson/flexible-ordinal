"""Category-order controls, learning-curve subsets, and within-dataset averaging."""

import json
import sys
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("sklearn", reason="benchmark extra not installed")

from benchmarks import compare
from benchmarks.compare import (
    aggregate,
    category_orders,
    nested_training_subsets,
)

# --- category-order controls -------------------------------------------------


def test_natural_order_always_runs_first():
    classes = (1, 2, 3, 4)
    orders = category_orders(classes, n_permutations=2, seed=0)
    assert orders[0] == ("natural", classes)


def test_permutations_exclude_both_the_identity_and_its_reversal():
    """Reversal preserves every ordinal adjacency, so it destroys no structure."""
    classes = tuple(range(1, 8))
    orders = category_orders(classes, n_permutations=20, seed=0)
    for name, order in orders[1:]:
        assert order != classes, f"{name} is the identity"
        assert order != classes[::-1], f"{name} is the reversal"


def test_permutations_are_distinct():
    orders = category_orders(tuple(range(1, 7)), n_permutations=10, seed=0)
    assert len({order for _, order in orders}) == len(orders)


def test_three_classes_yield_all_four_eligible_permutations():
    """K=3 has 3! - 2 = 4 eligible orders; a larger request must not exceed them."""
    orders = category_orders((1, 2, 3), n_permutations=99, seed=0)
    assert len(orders) == 5  # natural + 4
    assert len({o for _, o in orders[1:]}) == 4


def test_two_classes_have_no_eligible_permutation():
    assert category_orders((1, 2), n_permutations=5, seed=0) == [("natural", (1, 2))]


def test_zero_permutations_gives_only_the_natural_order():
    assert category_orders((1, 2, 3, 4), n_permutations=0, seed=0) == [("natural", (1, 2, 3, 4))]


def test_orders_are_deterministic_for_a_seed_and_differ_across_seeds():
    a = category_orders(tuple(range(1, 8)), 4, seed=5)
    b = category_orders(tuple(range(1, 8)), 4, seed=5)
    c = category_orders(tuple(range(1, 8)), 4, seed=6)
    assert a == b
    assert a != c


def test_orders_preserve_the_original_label_values():
    classes = ("poor", "fair", "good", "excellent")
    for _, order in category_orders(classes, 3, seed=0):
        assert sorted(order) == sorted(classes)


# --- learning-curve subsets --------------------------------------------------


def test_subsets_are_nested_and_keep_every_class():
    y = np.repeat([1, 2, 3], [60, 30, 4])
    subsets = nested_training_subsets(y, (1, 2, 3), [0.25, 0.5, 1.0], seed=0)
    assert set(subsets[1.0]) == set(range(len(y)))
    assert set(subsets[0.25]) <= set(subsets[0.5]) <= set(subsets[1.0])
    for fraction, rows in subsets.items():
        present = set(np.unique(y[rows]))
        assert present == {1, 2, 3}, f"fraction {fraction} lost a class"


def test_subsets_never_oversample():
    y = np.repeat([1, 2], 20)
    subsets = nested_training_subsets(y, (1, 2), [0.5, 1.0], seed=0)
    for rows in subsets.values():
        assert len(set(rows)) == len(rows)
        assert len(rows) <= len(y)


def test_a_class_with_one_row_survives_the_smallest_fraction():
    y = np.array([1] * 50 + [2] * 50 + [3])
    subsets = nested_training_subsets(y, (1, 2, 3), [0.1], seed=0)
    assert (y[subsets[0.1]] == 3).sum() == 1


# --- aggregation -------------------------------------------------------------


def _record(order_name, seed, nll, head="h"):
    return {
        "dataset": "d",
        "fraction": 1.0,
        "head": head,
        "loss": "l",
        "order_name": order_name,
        "init_seed": seed,
        "nll": nll,
        "rps": 0.0,
        "accuracy": 0.0,
        "rank_mae": 0.0,
        "cumulative_ece": 0.0,
        "classwise_ece": 0.0,
        "budget_limited": False,
    }


def test_permutations_are_averaged_within_a_seed_before_averaging_across_seeds():
    """Permuted fits of one dataset are repeated measures, not independent replicates.

    Seed 0 has permuted values 1.0 and 3.0 (mean 2.0); seed 1 has 2.0 and 4.0
    (mean 3.0). Collapsing first gives mean 2.5 over two seeds. Pooling all four
    values would give the same mean but an sd computed from four points, which
    would overstate precision.
    """
    records = [
        _record("permuted-0", 0, 1.0),
        _record("permuted-1", 0, 3.0),
        _record("permuted-0", 1, 2.0),
        _record("permuted-1", 1, 4.0),
    ]
    row = next(r for r in aggregate(records) if r["order"] == "permuted")
    assert row["n_seeds"] == 2 and row["n_fits"] == 4
    assert row["nll_mean"] == pytest.approx(2.5)
    assert row["nll_sd"] == pytest.approx(0.5)  # sd of [2.0, 3.0], not of all four


def test_natural_and_permuted_are_summarized_separately():
    records = [_record("natural", 0, 1.0), _record("permuted-0", 0, 9.0)]
    rows = {r["order"]: r for r in aggregate(records)}
    assert rows["natural"]["nll_mean"] == 1.0
    assert rows["permuted"]["nll_mean"] == 9.0


def _failure(order_name, seed, head="h"):
    return {
        "dataset": "d",
        "fraction": 1.0,
        "head": head,
        "loss": "l",
        "order_name": order_name,
        "init_seed": seed,
        "error": "boom",
    }


def test_failed_fits_are_excluded_from_metrics_but_counted():
    rows = aggregate([_record("natural", 0, 1.0), _failure("natural", 1)])
    assert len(rows) == 1
    assert (rows[0]["n_fits"], rows[0]["n_failed"]) == (1, 1)
    assert rows[0]["nll_mean"] == 1.0
    # The mean covers seed 0 only although seed 1 was attempted.
    assert rows[0]["incomplete_pairs"] is True


def test_a_configuration_whose_every_fit_failed_still_has_a_row():
    records = [_record("natural", 0, 1.0, head="a"), _failure("natural", 0, head="b")]
    rows = {r["head"]: r for r in aggregate(records)}
    assert (rows["b"]["n_fits"], rows["b"]["n_failed"]) == (0, 1)
    assert np.isnan(rows["b"]["nll_mean"]) and np.isnan(rows["b"]["nll_sd"])
    assert rows["b"]["nll_n_infinite"] == 0
    assert list(rows["a"]) == list(rows["b"])  # one CSV header fits every row


def test_incomplete_pairs_flag_every_row_of_the_affected_block_only():
    """A failure unpairs the comparisons in its own block, not in other blocks."""
    records = [
        _record("natural", 0, 1.0, head="a"),
        _record("natural", 1, 1.0, head="a"),
        _record("natural", 0, 2.0, head="b"),
        _failure("natural", 1, head="b"),
        _record("permuted-0", 0, 1.0, head="a"),
        _record("permuted-0", 0, 2.0, head="b"),
    ]
    flags = {(r["head"], r["order"]): r["incomplete_pairs"] for r in aggregate(records)}
    assert flags == {
        ("a", "natural"): True,
        ("b", "natural"): True,
        ("a", "permuted"): False,
        ("b", "permuted"): False,
    }


def test_complete_runs_have_no_failures_or_incomplete_pairs():
    records = [_record("natural", seed, 1.0, head=h) for seed in (0, 1) for h in ("a", "b")]
    for row in aggregate(records):
        assert (row["n_failed"], row["incomplete_pairs"]) == (0, False)


def test_budget_limited_propagates_to_the_summary():
    records = [_record("natural", 0, 1.0), _record("natural", 1, 1.0)]
    records[1]["budget_limited"] = True
    assert aggregate(records)[0]["budget_limited"] is True


# --- gradient-boosting records -----------------------------------------------


@pytest.fixture
def toy():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(240, 3))
    y = np.digitize(1.5 * X[:, 0] - X[:, 1] + rng.logistic(size=len(X)), [-1.0, 1.0])
    data = SimpleNamespace(name="toy", X=X, y=y, classes=(0, 1, 2))
    train, valid, test = np.arange(120), np.arange(120, 180), np.arange(180, 240)
    return data, (train, valid, test)


def _gbm_run_directory(tmp_path, loss):
    return tmp_path / "toy" / "fraction-1.0" / "natural" / "seed-0" / f"gbm-{loss}"


@pytest.mark.parametrize("loss", ["multiclass", "ordinal"])
def test_gbm_records_separate_the_selected_size_from_the_search_length(
    toy, tmp_path, monkeypatch, loss
):
    # Regression: best_iterations was written into both best_epoch and epochs_run.
    monkeypatch.setattr(compare, "GBM_PATIENCE", 1)
    data, rows = toy
    directory = _gbm_run_directory(tmp_path, loss)
    record = compare.run_fit(
        data, rows, data.classes, "gbm", loss, 0, compare.BUDGETS["default"], directory
    )
    assert record["stop_reason"] == "patience" and record["budget_limited"] is False
    assert record["epochs_run"] > record["best_epoch"]
    run = json.loads((directory / "run.json").read_text())
    assert run["epochs_run"] == record["epochs_run"]
    assert run["budget"] == {"max_iter": compare.GBM_MAX_ITER, "patience": 1, "stage": 25}
    if loss == "ordinal":
        assert [t["above"] for t in record["gbm_thresholds"]] == [0, 1]
        assert record["epochs_run"] == max(t["stages_run"] for t in record["gbm_thresholds"])
    else:
        assert "gbm_thresholds" not in record


def test_gbm_is_budget_limited_when_the_search_reaches_the_cap(toy, tmp_path, monkeypatch):
    # Previously flagged only when the selected size equalled the cap.
    monkeypatch.setattr(compare, "GBM_MAX_ITER", 50)
    monkeypatch.setattr(compare, "GBM_PATIENCE", 100)
    data, rows = toy
    directory = _gbm_run_directory(tmp_path, "multiclass")
    record = compare.run_fit(
        data, rows, data.classes, "gbm", "multiclass", 0, compare.BUDGETS["default"], directory
    )
    assert (record["stop_reason"], record["epochs_run"]) == ("max_iter", 50)
    assert record["budget_limited"] is True


# --- exit status --------------------------------------------------------------


def _run_main(monkeypatch, tmp_path, toy, fail):
    data, _ = toy
    monkeypatch.setattr(
        compare,
        "fetch",
        lambda name: SimpleNamespace(**vars(data), frequencies={}, source="", citation=""),
    )

    def fake_run_fit(data, rows, order, head, loss, seed, budget, directory):
        if (head, loss) in fail:
            raise RuntimeError("boom")
        return {
            **_record(directory.parent.parent.name, seed, 1.0, head=head),
            "dataset": data.name,
            "loss": loss,
            "seconds": 0.0,
        }

    monkeypatch.setattr(compare, "run_fit", fake_run_fit)
    models = ["softmax/nll", "proportional_odds/nll"]
    argv = [
        "compare.py",
        "--datasets",
        "toy",
        "--seeds",
        "0",
        "1",
        "--output",
        str(tmp_path / "out"),
    ]
    monkeypatch.setattr(sys, "argv", [*argv, "--models", *models])
    compare.main()


def test_runner_exits_nonzero_after_a_failed_fit_but_writes_every_result(
    toy, tmp_path, monkeypatch, capsys
):
    with pytest.raises(SystemExit) as exit_info:
        _run_main(monkeypatch, tmp_path, toy, fail={("softmax", "nll")})
    assert exit_info.value.code == 1
    records = json.loads((tmp_path / "out" / "records.json").read_text())
    assert sum("error" in r for r in records) == 2 and len(records) == 4
    summary = (tmp_path / "out" / "summary.csv").read_text().splitlines()
    header = summary[0].split(",")
    assert {"n_failed", "incomplete_pairs"} <= set(header)
    assert "2 fit(s) failed" in capsys.readouterr().out


def test_runner_exits_normally_when_every_fit_succeeds(toy, tmp_path, monkeypatch):
    _run_main(monkeypatch, tmp_path, toy, fail=set())
    assert len(json.loads((tmp_path / "out" / "records.json").read_text())) == 4
