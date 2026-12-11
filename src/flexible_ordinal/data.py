"""Input validation and explicit ordinal-label encoding. No inferred ordering."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from numpy.typing import ArrayLike

Label = str | int
"""A category label: a string or an integer, never a float or a boolean."""


def features(X: ArrayLike, n_features: int | None = None, name: str = "X") -> torch.Tensor:
    """Convert a finite numeric matrix to a CPU float64 tensor.

    Conversion is float64, not float32, so that large-offset predictors such as
    unix timestamps keep their distinctions: 1700000001 and 1700000002 collapse
    to one float32 value. Centering and scaling happen in this precision; the
    model casts only the standardized values down to its parameter dtype.
    """
    if isinstance(X, torch.Tensor):
        X = X.detach().cpu().numpy()
    array = np.asarray(X)
    if array.ndim != 2 or 0 in array.shape:
        raise ValueError(
            f"{name} must be a nonempty matrix of shape (rows, features); got shape {array.shape}."
        )
    if array.dtype.kind not in "biuf":
        raise ValueError(f"Encode categorical predictors in {name} as numeric columns first.")
    tensor = torch.tensor(array, dtype=torch.float64)
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} must contain finite values; handle missing predictors first.")
    if n_features is not None and tensor.shape[1] != n_features:
        raise ValueError(f"Expected {n_features} features in {name}, got {tensor.shape[1]}.")
    return tensor


def class_order(classes: Sequence[Label] | ArrayLike) -> tuple[Label, ...]:
    """Require a known, unique sequence of either string or integer labels.

    Element types are checked by value rather than by NumPy dtype, so an object
    array of strings is as acceptable as a fixed-width one. Booleans are not
    integer labels here; mixed string/integer sequences are rejected.

    NumPy scalars (``np.int64``, ``np.str_``) are converted to the equivalent
    Python values. ``sorted(set(y))`` on a NumPy array yields such scalars, and a
    checkpoint holding them could not be reopened by ``torch.load`` with
    ``weights_only=True``.
    """
    array = np.asarray(classes, dtype=object)
    if array.ndim != 1 or len(array) < 2:
        raise ValueError("classes must be at least two ordered string or integer labels.")
    values = tuple(
        value.item() if isinstance(value, np.generic) else value for value in array.tolist()
    )
    strings = all(isinstance(value, str) for value in values)
    integers = all(isinstance(value, int) and not isinstance(value, bool) for value in values)
    if not (strings or integers):
        raise ValueError("classes must be at least two ordered string or integer labels.")
    if len(set(values)) != len(values):
        raise ValueError("classes must be unique and listed from lowest to highest.")
    return values


def labels(
    y: ArrayLike,
    classes: Sequence[Label],
    n_rows: int,
    name: str = "y",
) -> torch.Tensor:
    """Map labels to zero-based positions in the supplied category order."""
    if isinstance(y, torch.Tensor):
        y = y.detach().cpu().numpy()
    array = np.asarray(y)
    if array.ndim != 1 or len(array) != n_rows:
        raise ValueError(
            f"{name} must be a vector with one label per row of X; "
            f"got shape {array.shape} for {n_rows} rows."
        )
    lookup = {value: rank for rank, value in enumerate(classes)}
    values = array.tolist()
    try:
        ranks = [lookup[value] for value in values]
    except (KeyError, TypeError) as error:
        unknown = []
        for value in values:
            try:
                known = value in lookup
            except TypeError:  # unhashable entries
                known = False
            if not known and value not in unknown:
                unknown.append(value)
        shown = ", ".join(repr(value) for value in unknown[:5])
        more = f" and {len(unknown) - 5} more" if len(unknown) > 5 else ""
        raise ValueError(
            f"Every target must be present in the supplied classes; {name} contains "
            f"{shown}{more}, not in {tuple(classes)!r}."
        ) from error
    return torch.tensor(ranks, dtype=torch.long)
