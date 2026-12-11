"""Category-order controls, learning-curve subsets, and within-dataset averaging."""

import numpy as np
import pytest

pytest.importorskip("sklearn", reason="benchmark extra not installed")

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


def _record(order_name, seed, nll):
    return {
        "dataset": "d",
        "fraction": 1.0,
        "head": "h",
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


def test_failed_fits_are_excluded_from_summaries_but_not_from_records():
    records = [
        _record("natural", 0, 1.0),
        {
            "dataset": "d",
            "fraction": 1.0,
            "head": "h",
            "loss": "l",
            "order_name": "natural",
            "init_seed": 1,
            "error": "boom",
        },
    ]
    rows = aggregate(records)
    assert len(rows) == 1 and rows[0]["n_fits"] == 1


def test_budget_limited_propagates_to_the_summary():
    records = [_record("natural", 0, 1.0), _record("natural", 1, 1.0)]
    records[1]["budget_limited"] = True
    assert aggregate(records)[0]["budget_limited"] is True
