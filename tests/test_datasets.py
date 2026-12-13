"""Dataset registry, parsing, and integrity checks.

Tests that reach the network only run when FLEXIBLE_ORDINAL_NETWORK_TESTS=1, so
the default suite stays offline and deterministic.
"""

import hashlib
import os
import re

import numpy as np
import pytest

from flexible_ordinal import datasets as ds

needs_network = pytest.mark.skipif(
    os.environ.get("FLEXIBLE_ORDINAL_NETWORK_TESTS") != "1",
    reason="set FLEXIBLE_ORDINAL_NETWORK_TESTS=1 to run download tests",
)

ALL_SPECS = list(ds.SPECS.values()) + list(ds.FIREMAN_BALANCED.values())


# --- registry integrity (offline) -------------------------------------------


@pytest.mark.parametrize("spec", ALL_SPECS, ids=lambda s: s.name)
def test_every_spec_is_self_consistent(spec):
    assert re.fullmatch(r"[0-9a-f]{64}", spec.sha256), "sha256 must be 64 hex chars"
    assert spec.reader in ds.READERS
    assert spec.n_rows > 0 and spec.n_features > 0
    assert len(spec.classes) >= 2
    assert len(set(spec.classes)) == len(spec.classes), "classes must be unique"
    assert list(spec.classes) == sorted(spec.classes), "declared low to high"
    assert spec.url.startswith("https://")


def test_declared_label_sets_are_not_assumed_to_start_at_one():
    """LEV starts at 0 and SWD at 2; renumbering them would mislabel both."""
    assert ds.describe("lev").classes == (0, 1, 2, 3, 4)
    assert ds.describe("swd").classes == (2, 3, 4, 5)


def test_balanced_fireman_uses_a_different_encoding_from_the_full_file():
    """Upstream labels the balanced splits 0-15 and the full file 1-16."""
    assert ds.describe("fireman").classes == tuple(range(1, 17))
    assert ds.FIREMAN_BALANCED["train"].classes == tuple(range(0, 16))


def test_unknown_dataset_is_rejected():
    with pytest.raises(ValueError, match="Unknown dataset"):
        ds.describe("mnist")


def test_list_datasets_matches_the_registry():
    assert ds.list_datasets() == sorted(ds.SPECS)


# --- readers (offline) -------------------------------------------------------


def test_arff_reader_skips_header_and_comments():
    text = "% comment\n@relation r\n@attribute a numeric\n@data\n1,2\n3,4\n"
    np.testing.assert_array_equal(ds._read_arff(text), [[1, 2], [3, 4]])


def test_semicolon_reader_drops_the_header_row():
    np.testing.assert_array_equal(
        ds._read_delimited("a;b\n1;2\n3;4\n", ";"),
        [[1, 2], [3, 4]],
    )


def test_target_column_position_differs_by_reader():
    table = np.array([[1.0, 2.0, 3.0]])
    np.testing.assert_array_equal(ds._split_last(table)[1], [3.0])
    np.testing.assert_array_equal(ds._split_first(table)[1], [1.0])


# --- cache and verification (offline) ---------------------------------------


def test_cache_directory_follows_the_environment(tmp_path, monkeypatch):
    monkeypatch.setenv(ds.CACHE_ENV, str(tmp_path))
    assert ds.cache_dir() == tmp_path
    assert ds.cache_dir(tmp_path / "other") == tmp_path / "other"


def test_missing_cache_without_download_is_reported(tmp_path):
    with pytest.raises(FileNotFoundError, match="not cached"):
        ds.fetch("esl", cache=tmp_path, download=False)


def test_a_cached_file_with_the_wrong_checksum_is_not_trusted(tmp_path):
    spec = ds.describe("esl")
    (tmp_path / spec.cached_name).write_bytes(b"not the real dataset")
    # download=False, so the stale file cannot be silently replaced or used.
    with pytest.raises(FileNotFoundError, match="fails its checksum"):
        ds.fetch("esl", cache=tmp_path, download=False)
    # ...and it is kept for inspection rather than deleted without a replacement.
    assert (tmp_path / spec.cached_name).exists()


def test_a_correctly_checksummed_cache_entry_is_used_without_network(tmp_path):
    """Build a fake dataset whose checksum matches a patched spec."""
    text = "@data\n" + "\n".join(f"1,2,3,4,{1 + i % 2}" for i in range(6)) + "\n"
    payload = text.encode()
    spec = ds.DatasetSpec(
        name="fake",
        url="https://example.invalid/fake.arff",
        sha256=hashlib.sha256(payload).hexdigest(),
        reader="arff_target_last",
        classes=(1, 2),
        n_rows=6,
        n_features=4,
        source="s",
        citation="c",
        filename="fake.arff",
    )
    (tmp_path / "fake.arff").write_bytes(payload)
    loaded = ds._load(spec, tmp_path, download=False, timeout=1)
    assert loaded.frequencies == {1: 3, 2: 3}
    assert loaded.X.shape == (6, 4)


def test_parse_rejects_an_unexpected_shape(tmp_path):
    payload = b"@data\n1,2,3\n"
    spec = ds.DatasetSpec(
        name="fake",
        url="https://example.invalid/f.arff",
        sha256=hashlib.sha256(payload).hexdigest(),
        reader="arff_target_last",
        classes=(1, 2),
        n_rows=99,
        n_features=2,
        source="s",
        citation="c",
        filename="f.arff",
    )
    (tmp_path / "f.arff").write_bytes(payload)
    with pytest.raises(ValueError, match="upstream layout changed"):
        ds._load(spec, tmp_path, download=False, timeout=1)


def test_parse_rejects_unexpected_labels(tmp_path):
    payload = b"@data\n1,2,7\n3,4,8\n"
    spec = ds.DatasetSpec(
        name="fake",
        url="https://example.invalid/g.arff",
        sha256=hashlib.sha256(payload).hexdigest(),
        reader="arff_target_last",
        classes=(1, 2),
        n_rows=2,
        n_features=2,
        source="s",
        citation="c",
        filename="g.arff",
    )
    (tmp_path / "g.arff").write_bytes(payload)
    with pytest.raises(ValueError, match="contains labels"):
        ds._load(spec, tmp_path, download=False, timeout=1)


# --- stratified splitting (offline) -----------------------------------------


def test_split_is_a_disjoint_partition_preserving_frequencies():
    rng = np.random.default_rng(0)
    y = rng.choice([10, 20, 30], size=600, p=[0.6, 0.3, 0.1])
    train, valid, test = ds.stratified_split(y, (10, 20, 30), seed=1)
    joined = np.concatenate([train, valid, test])
    assert len(joined) == len(y) and len(set(joined.tolist())) == len(y)
    for part in (train, valid, test):
        assert set(np.unique(y[part])) <= {10, 20, 30}
    shares = [(y[train] == c).mean() for c in (10, 20, 30)]
    np.testing.assert_allclose(shares, [0.6, 0.3, 0.1], atol=0.05)


def test_split_is_deterministic_for_a_seed():
    y = np.repeat([1, 2, 3], 40)
    a = ds.stratified_split(y, (1, 2, 3), seed=7)
    b = ds.stratified_split(y, (1, 2, 3), seed=7)
    for left, right in zip(a, b, strict=True):
        np.testing.assert_array_equal(left, right)


def test_every_class_reaches_the_training_split_even_when_very_rare():
    y = np.array([1] * 50 + [2] * 50 + [3] * 2)  # class 3 has two rows
    train, _, _ = ds.stratified_split(y, (1, 2, 3), seed=0)
    assert (y[train] == 3).sum() >= 1


@pytest.mark.parametrize("n_rare", [3, 4, 5, 6])
def test_a_class_with_enough_rows_reaches_every_split(n_rare):
    # Regression: clipping used to collapse the cuts, giving e.g. 3/0/2 for five rows.
    y = np.array(["common"] * 100 + ["rare"] * n_rare)
    parts = ds.stratified_split(y, ("common", "rare"), seed=0)
    counts = [int((y[part] == "rare").sum()) for part in parts]
    assert sum(counts) == n_rare
    assert min(counts) >= 1, counts
    assert counts[0] == max(counts), counts  # training keeps priority


def test_a_class_smaller_than_the_number_of_splits_fills_training_first():
    y = np.array(["common"] * 100 + ["rare"] * 2)
    parts = ds.stratified_split(y, ("common", "rare"), seed=0)
    assert [int((y[part] == "rare").sum()) for part in parts] == [1, 1, 0]


def _legacy_counts(n, fractions):
    """Per-split counts from the v0.2.0 allocation, before the collapsed-cut fix."""
    shares = np.asarray(fractions, dtype=float) / sum(fractions)
    cuts = np.cumsum([round(share * n) for share in shares[:-1]])
    cuts = np.clip(cuts, 1, n - (len(shares) - 1))
    return np.diff(np.concatenate([[0], cuts, [n]])).tolist()


@pytest.mark.parametrize(
    "fractions",
    [(0.6, 0.2, 0.2), (0.8, 0.1, 0.1), (0.5, 0.5), (0.7, 0.15, 0.1, 0.05)],
)
def test_the_fix_only_changes_allocations_that_emptied_a_split(fractions):
    """Benchmarks stay reproducible: valid v0.2.0 allocations are unchanged."""
    for n in range(len(fractions), 120):
        y = np.zeros(n, dtype=int)
        parts = ds.stratified_split(y, (0,), fractions=fractions, seed=3)
        counts = [len(part) for part in parts]
        legacy = _legacy_counts(n, fractions)
        assert min(counts) >= 1, (n, counts)
        if min(legacy) >= 1:
            assert counts == legacy, (n, counts, legacy)


def test_invalid_fraction_specifications_are_rejected():
    y = np.repeat([1, 2], 10)
    with pytest.raises(ValueError, match="at least two positive shares"):
        ds.stratified_split(y, (1, 2), fractions=(1.0,))
    with pytest.raises(ValueError, match="at least two positive shares"):
        ds.stratified_split(y, (1, 2), fractions=(0.5, -0.5))


def test_split_reports_a_class_with_no_observations():
    with pytest.raises(ValueError, match="no observations"):
        ds.stratified_split(np.array([1, 1, 2]), (1, 2, 3))


# --- downloads (network) -----------------------------------------------------


@needs_network
@pytest.mark.parametrize("name", ds.list_datasets())
def test_each_dataset_downloads_and_matches_its_spec(name, tmp_path):
    spec = ds.describe(name)
    loaded = ds.fetch(name, cache=tmp_path)
    assert loaded.X.shape == (spec.n_rows, spec.n_features)
    assert loaded.classes == spec.classes
    assert loaded.X.dtype == np.float64
    assert sum(loaded.frequencies.values()) == spec.n_rows


@needs_network
def test_balanced_fireman_partition_totals_the_published_count():
    splits = ds.fetch_fireman_balanced()
    assert sum(len(d.X) for d in splits.values()) == 40688


# --- optional benchmark extra ------------------------------------------------


def _run_python(code):
    """Run code in a fresh interpreter that sees the same import path as this one.

    pytest's `pythonpath` setting only edits this process's sys.path, so without
    passing it on, a child process cannot import an uninstalled source checkout.
    """
    import subprocess
    import sys

    env = {**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)}
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
    )


def test_core_package_imports_without_the_benchmark_extra():
    """numpy and torch only: nothing in the core may import scikit-learn."""
    code = (
        "import sys; sys.modules['sklearn'] = None\n"
        "import flexible_ordinal\n"
        "from flexible_ordinal import fit, evaluate, save, load, datasets\n"
        "print('core ok')\n"
    )
    out = _run_python(code)
    assert out.returncode == 0, out.stderr
    assert "core ok" in out.stdout


def test_gbm_module_reports_the_missing_extra_clearly():
    code = (
        "import builtins\n"
        "real = builtins.__import__\n"
        "def fake(name, *a, **k):\n"
        "    if name.startswith('sklearn'):\n"
        "        raise ModuleNotFoundError('No module named sklearn')\n"
        "    return real(name, *a, **k)\n"
        "builtins.__import__ = fake\n"
        "try:\n"
        "    import flexible_ordinal.gbm\n"
        "except ModuleNotFoundError as e:\n"
        "    print('MSG:', e)\n"
    )
    out = _run_python(code)
    assert "flexible-ordinal[benchmark]" in out.stdout, out.stdout + out.stderr


# --- split validation --------------------------------------------------------


@pytest.mark.parametrize("seed", range(5))
@pytest.mark.parametrize("fractions", [(0.6, 0.2, 0.2), (0.5, 0.5), (0.7, 0.1, 0.1, 0.1)])
@pytest.mark.parametrize("label_type", [int, str])
def test_splits_contain_every_row_exactly_once(seed, fractions, label_type):
    rng = np.random.default_rng(seed)
    counts = [1, 2, 3, 4, 7, 40]  # rare categories included
    ranks = rng.permutation(np.repeat(np.arange(len(counts)), counts))
    classes = tuple(label_type(rank) if label_type is int else f"c{rank}" for rank in range(6))
    y = np.asarray(classes, dtype=object if label_type is str else int)[ranks]
    parts = ds.stratified_split(y, classes, fractions=fractions, seed=seed)
    np.testing.assert_array_equal(np.sort(np.concatenate(parts)), np.arange(len(y)))


@pytest.mark.parametrize(
    ("classes", "message"),
    [
        ((0, 1), r"not in \(0, 1\)"),  # rows of class 2 would be dropped
        ((0, 0, 1, 2), "unique"),  # rows of class 0 would be split twice
        ((0, "1", 2), "string or integer labels"),
    ],
)
def test_split_rejects_classes_that_would_drop_or_repeat_rows(classes, message):
    with pytest.raises(ValueError, match=message):
        ds.stratified_split(np.repeat([0, 1, 2], 4), classes, seed=0)


@pytest.mark.parametrize("fractions", [(0.5, float("nan")), (float("inf"), 1.0), (0.5, 0.0)])
def test_split_rejects_non_finite_or_zero_fractions(fractions):
    with pytest.raises(ValueError, match="at least two positive shares, each finite"):
        ds.stratified_split(np.repeat([0, 1], 5), (0, 1), fractions=fractions)


def test_split_requires_a_label_vector():
    with pytest.raises(ValueError, match="vector of labels"):
        ds.stratified_split(np.zeros((6, 2), dtype=int), (0, 1))
