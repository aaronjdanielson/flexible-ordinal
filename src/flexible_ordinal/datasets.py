"""Ordinal benchmark datasets, fetched on demand and verified by checksum.

No data is bundled in the wheel: each dataset is downloaded from its upstream
source on first use, checked against a recorded SHA-256, and cached. Set
FLEXIBLE_ORDINAL_DATA to choose the cache directory; the default is
~/.cache/flexible_ordinal.

Every spec declares its class order explicitly. That order is never inferred by
sorting at load time, and the labels are not renumbered: SWD is labelled 2..5
and LEV 0..4, so an assumed 1..K range would silently mislabel both.

Shapes, feature counts, and label sets are asserted against the recorded spec
after parsing, so a changed upstream file fails loudly rather than quietly
altering a benchmark.
"""

from __future__ import annotations

import csv
import hashlib
import io
import os
import urllib.error
import urllib.request
import zipfile
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from .data import class_order, labels

if TYPE_CHECKING:
    from numpy.typing import ArrayLike

    from .data import Label

CACHE_ENV = "FLEXIBLE_ORDINAL_DATA"


@dataclass(frozen=True)
class DatasetSpec:
    """Everything needed to fetch, verify, and interpret one benchmark."""

    name: str
    url: str
    sha256: str
    reader: str
    classes: tuple
    n_rows: int
    n_features: int
    source: str
    citation: str
    member: str = ""  # file to extract when the download is a zip
    filename: str = ""

    @property
    def cached_name(self):
        return self.filename or self.member or self.url.rsplit("/", 1)[-1]


@dataclass
class Dataset:
    """A loaded benchmark: numeric features, original labels, and the class order."""

    name: str
    X: np.ndarray
    y: np.ndarray
    classes: tuple
    source: str
    citation: str
    frequencies: dict = field(default_factory=dict)

    def __repr__(self):
        return (
            f"Dataset(name={self.name!r}, rows={len(self.X)}, "
            f"features={self.X.shape[1]}, classes={len(self.classes)})"
        )


_UCI_WINE = "https://archive.ics.uci.edu/static/public/186/wine+quality.zip"
_OPENML = "https://openml.org/data/v1/download"
_CORN = (
    "https://raw.githubusercontent.com/Raschka-research-group/"
    "corn-ordinal-neuralnet/main/datasets/firemen"
)

SPECS = {
    "wine_red": DatasetSpec(
        name="wine_red",
        url=_UCI_WINE,
        member="winequality-red.csv",
        sha256="4a402cf041b025d4566d954c3b9ba8635a3a8a01e039005d97d6a710278cf05e",
        reader="csv_semicolon_target_last",
        classes=(3, 4, 5, 6, 7, 8),
        n_rows=1599,
        n_features=11,
        source="UCI Wine Quality (red); sensory quality score 0-10.",
        citation="Cortez et al. (2009), UCI dataset 186.",
    ),
    "wine_white": DatasetSpec(
        name="wine_white",
        url=_UCI_WINE,
        member="winequality-white.csv",
        sha256="76c3f809815c17c07212622f776311faeb31e87610d52c26d87d6e361b169836",
        reader="csv_semicolon_target_last",
        classes=(3, 4, 5, 6, 7, 8, 9),
        n_rows=4898,
        n_features=11,
        source="UCI Wine Quality (white); sensory quality score 0-10.",
        citation="Cortez et al. (2009), UCI dataset 186.",
    ),
    "era": DatasetSpec(
        name="era",
        url=f"{_OPENML}/53564/ERA.arff",
        sha256="63cbcf3ada57aee50562f197793c94214d1e39a26726cd95549001f18b9227b8",
        reader="arff_target_last",
        classes=tuple(range(1, 10)),
        n_rows=1000,
        n_features=4,
        source="Employee Rejection/Acceptance (OpenML did 1030).",
        citation="Ben-David; ORCA benchmark collection.",
    ),
    "esl": DatasetSpec(
        name="esl",
        url=f"{_OPENML}/53561/ESL.arff",
        sha256="e48c687b7bbb3b56c0ad9d324c2cae12f3a8645793bedd7877547ba37f648a66",
        reader="arff_target_last",
        classes=tuple(range(1, 10)),
        n_rows=488,
        n_features=4,
        source="Employee Selection (OpenML did 1027).",
        citation="Ben-David; ORCA benchmark collection.",
    ),
    "lev": DatasetSpec(
        name="lev",
        url=f"{_OPENML}/53563/LEV.arff",
        sha256="7f7be1a4e913a959d033b282c445b1ed3ca347a6fca7400f4b674527d8013256",
        reader="arff_target_last",
        classes=(0, 1, 2, 3, 4),
        n_rows=1000,
        n_features=4,
        source="Lecturers Evaluation (OpenML did 1029); labels are 0-4, not 1-5.",
        citation="Ben-David; ORCA benchmark collection.",
    ),
    "swd": DatasetSpec(
        name="swd",
        url=f"{_OPENML}/53562/SWD.arff",
        sha256="e943b8f9c1ae15f4e5d7042ed695f60494ce27af0e73411d16da0fccaf8343a5",
        reader="arff_target_last",
        classes=(2, 3, 4, 5),
        n_rows=1000,
        n_features=10,
        source="Social Workers Decisions (OpenML did 1028); labels are 2-5, not 1-4.",
        citation="Ben-David; ORCA benchmark collection.",
    ),
    "fireman": DatasetSpec(
        name="fireman",
        url=f"{_CORN}/fireman_example.csv",
        sha256="76b0bf66aa8a7ca87ada92029e780eb1d467d8afeae5d774eb565bd157966e04",
        reader="csv_target_first",
        classes=tuple(range(1, 17)),
        n_rows=40768,
        n_features=10,
        source="Fireman example as distributed with the CORN experiments.",
        citation="Shi, Cao and Raschka (2021), arXiv:2111.08851.",
    ),
}

# The CORN paper's fixed balanced partition, kept separate from the full dataset
# because using it changes the benchmark rather than just the split. Note the
# label encoding differs from the full file: 0-15 here, 1-16 there.
FIREMAN_BALANCED = {
    split: DatasetSpec(
        name=f"fireman_balanced_{split}",
        url=f"{_CORN}/fireman_example_balanced_{split}.csv",
        sha256=digest,
        reader="csv_target_first",
        classes=tuple(range(0, 16)),
        n_rows=rows,
        n_features=10,
        source=(
            f"CORN balanced fireman {split} split. Labelled 0-15 upstream, while "
            "the full fireman_example.csv is labelled 1-16; the 16 ordered "
            "categories correspond in order but the encodings differ."
        ),
        citation="Shi, Cao and Raschka (2021), arXiv:2111.08851.",
    )
    for split, digest, rows in [
        ("train", "8c709abfc84cf98ce6d2451f8ec17fe290eaee02c321d7e7298d5ab4a3ee4504", 30922),
        ("valid", "6646c2f35233d89536069407de92418525bce9da6b1e6981fcd6967f10212862", 1628),
        ("test", "7855b95a1a8e16ae957c43b69edda52d29a145a73ccace033515e87580438b0b", 8138),
    ]
}


def list_datasets() -> list[str]:
    """Names accepted by `fetch`."""
    return sorted(SPECS)


def describe(name: str) -> DatasetSpec:
    """Return the spec for one dataset without downloading anything."""
    if name not in SPECS:
        raise ValueError(f"Unknown dataset {name!r}; choose from {list_datasets()}.")
    return SPECS[name]


def cache_dir(override: str | os.PathLike[str] | None = None) -> Path:
    """Resolve the download cache directory."""
    if override is not None:
        return Path(override)
    configured = os.environ.get(CACHE_ENV)
    if configured:
        return Path(configured)
    return Path.home() / ".cache" / "flexible_ordinal"


def _digest(payload):
    return hashlib.sha256(payload).hexdigest()


def _download(spec, destination, timeout):
    try:
        with urllib.request.urlopen(spec.url, timeout=timeout) as response:
            payload = response.read()
    except (urllib.error.URLError, OSError) as error:
        raise ConnectionError(
            f"Could not download {spec.name} from {spec.url}: {error}. "
            f"Fetch it manually and place it at {destination}."
        ) from error
    if spec.member:
        with zipfile.ZipFile(io.BytesIO(payload)) as archive:
            payload = archive.read(spec.member)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes(payload)
    return payload


def _payload(spec, directory, download, timeout):
    """Return verified bytes, downloading into the cache only if needed."""
    path = Path(directory) / spec.cached_name
    if path.exists():
        payload = path.read_bytes()
        if _digest(payload) == spec.sha256:
            return payload
        if not download:
            # No verified copy is available. Keep the file: without a replacement,
            # deleting it only hides the evidence of what went wrong.
            raise FileNotFoundError(
                f"Cached {spec.name} at {path} fails its checksum and download=False. "
                "Delete it or allow a download to replace it."
            )
        path.unlink()  # corrupt or stale; re-fetch below
    if not download:
        raise FileNotFoundError(f"{spec.name} is not cached at {path} and download=False.")
    payload = _download(spec, path, timeout)
    actual = _digest(payload)
    if actual != spec.sha256:
        path.unlink(missing_ok=True)
        raise ValueError(
            f"Checksum mismatch for {spec.name}: expected {spec.sha256}, got {actual}. "
            "The upstream file changed; do not silently benchmark on different data."
        )
    return payload


def _read_arff(text):
    rows, in_data = [], False
    for line in text.splitlines():
        stripped = line.strip()
        if not in_data:
            in_data = stripped.lower().startswith("@data")
            continue
        if stripped and not stripped.startswith("%"):
            rows.append(stripped.split(","))
    return np.asarray(rows, dtype=np.float64)


def _read_delimited(text, delimiter):
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    next(reader)  # header
    return np.asarray([row for row in reader if row], dtype=np.float64)


READERS = {
    "arff_target_last": lambda text: _split_last(_read_arff(text)),
    "csv_semicolon_target_last": lambda text: _split_last(_read_delimited(text, ";")),
    "csv_target_first": lambda text: _split_first(_read_delimited(text, ",")),
}


def _split_last(table):
    return table[:, :-1], table[:, -1]


def _split_first(table):
    return table[:, 1:], table[:, 0]


def _parse(spec, payload):
    X, raw = READERS[spec.reader](payload.decode("utf-8", errors="replace"))
    y = raw.astype(np.int64)
    if not np.array_equal(y, raw):
        raise ValueError(f"{spec.name} has non-integer labels.")
    if X.shape != (spec.n_rows, spec.n_features):
        raise ValueError(
            f"{spec.name} parsed to {X.shape}, expected "
            f"{(spec.n_rows, spec.n_features)}; the upstream layout changed."
        )
    observed = tuple(sorted(set(y.tolist())))
    if observed != tuple(sorted(spec.classes)):
        raise ValueError(f"{spec.name} contains labels {observed}, expected {spec.classes}.")
    return X, y


def fetch(
    name: str,
    cache: str | os.PathLike[str] | None = None,
    download: bool = True,
    timeout: float = 120,
) -> Dataset:
    """Load one benchmark, downloading and caching it if necessary.

    Returns a Dataset whose `classes` is the declared order, whose `X` is float64,
    and whose `y` holds the original labels rather than renumbered ranks.

    Parameters
    ----------
    name : str
        One of `list_datasets()`.
    cache : path-like, optional
        Cache directory. Defaults to ``$FLEXIBLE_ORDINAL_DATA`` or
        ``~/.cache/flexible_ordinal``.
    download : bool, default True
        Download when no verified cached copy exists. With ``False``, a missing
        or corrupt cache entry raises `FileNotFoundError`.
    timeout : float, default 120
        Network timeout in seconds.

    Raises
    ------
    ValueError
        Unknown name, checksum mismatch after download, or an upstream file
        whose parsed shape or label set differs from the recorded spec.
    ConnectionError
        The download failed.
    """
    spec = describe(name)
    return _load(spec, cache, download, timeout)


def fetch_fireman_balanced(
    cache: str | os.PathLike[str] | None = None,
    download: bool = True,
    timeout: float = 180,
) -> dict[str, Dataset]:
    """The CORN balanced train/valid/test partition, as three Datasets.

    This is a different benchmark from `fetch("fireman")`, not merely a split of
    it: the partition is fixed upstream and its class counts are equalized.
    """
    return {
        split: _load(spec, cache, download, timeout) for split, spec in FIREMAN_BALANCED.items()
    }


def _load(spec, cache, download, timeout):
    directory = cache_dir(cache)
    payload = _payload(spec, directory, download, timeout)
    X, y = _parse(spec, payload)
    counts = {label: int((y == label).sum()) for label in spec.classes}
    return Dataset(
        name=spec.name,
        X=X,
        y=y,
        classes=spec.classes,
        source=spec.source,
        citation=spec.citation,
        frequencies=counts,
    )


def stratified_split(
    y: ArrayLike,
    classes: Sequence[Label],
    fractions: Sequence[float] = (0.6, 0.2, 0.2),
    seed: int = 0,
) -> tuple[np.ndarray, ...]:
    """Split row indices by class, preserving the natural class frequencies.

    Rare categories are the reason this is not a plain shuffle: `fit` requires
    every declared class in the training split, so each class contributes at
    least one row to the first split before the remainder is divided
    proportionally. A class with at least as many rows as there are splits
    places at least one row in every split; a class with fewer fills the
    splits in order, so training keeps priority.

    Parameters
    ----------
    y : array-like of shape (n_rows,)
        Category labels, each one of `classes`.
    classes : sequence of labels
        Every category, listed once. Each must occur in ``y``.
    fractions : sequence of float, default (0.6, 0.2, 0.2)
        Positive, finite relative split sizes; normalized to sum to one. Integer
        rounding and the coverage rules above take precedence over exact shares.
    seed : int, default 0
        Seed for the per-class shuffles.

    Returns
    -------
    tuple of ndarray
        One sorted array of row indices per fraction, e.g. ``(train, valid, test)``.
        Together they contain every row exactly once.

    Raises
    ------
    ValueError
        Repeated classes, a label in `y` that is not in `classes`, a class
        with no rows, or invalid fractions. Each would otherwise drop rows
        or place a row in more than one split.
    """
    shares_in = np.asarray(fractions, dtype=np.float64)
    valid = shares_in.ndim == 1 and len(shares_in) >= 2
    if not (valid and np.isfinite(shares_in).all() and (shares_in > 0).all()):
        raise ValueError(
            f"fractions must be at least two positive shares, each finite; got {fractions!r}."
        )
    total = float(shares_in.sum())
    shares = [float(f) / total for f in shares_in]
    classes = class_order(classes, minimum=1)
    # Every row maps to exactly one class, so no row is dropped or repeated.
    y_array = np.asarray(y)
    if y_array.ndim != 1:
        raise ValueError(f"y must be a vector of labels; got shape {y_array.shape}.")
    ranks = labels(y_array, classes, len(y_array), name="y").numpy()
    rng = np.random.default_rng(seed)
    buckets: list[list[np.ndarray]] = [[] for _ in shares]
    for rank, label in enumerate(classes):
        rows = np.flatnonzero(ranks == rank)
        if len(rows) == 0:
            raise ValueError(f"Class {label!r} has no observations.")
        rng.shuffle(rows)
        if len(rows) < len(shares):
            # Too few rows to appear everywhere: training keeps priority.
            for index, row in enumerate(rows):
                buckets[index].append(np.array([row]))
            continue
        cuts = np.cumsum([round(share * len(rows)) for share in shares[:-1]])
        cuts = np.clip(cuts, 1, len(rows) - (len(shares) - 1))
        # Clipping can leave neighboring cuts equal, which would empty a split
        # even though there are enough rows for all of them. Separate them; the
        # last cut is then at most len(rows) - 1, so the final split is nonempty.
        for index in range(1, len(cuts)):
            cuts[index] = max(cuts[index], cuts[index - 1] + 1)
        for bucket, part in zip(buckets, np.split(rows, cuts), strict=True):
            bucket.append(part)
    return tuple(
        np.sort(np.concatenate(bucket)) if bucket else np.empty(0, dtype=int) for bucket in buckets
    )
