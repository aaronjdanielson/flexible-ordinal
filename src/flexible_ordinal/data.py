"""Input validation and explicit ordinal-label encoding. No inferred ordering."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from numpy.typing import ArrayLike

Label = str | int
"""A category label: a string or an integer, never a float or a boolean."""


def feature_names(X: ArrayLike) -> tuple[str, ...] | None:
    """String column names of a DataFrame-like X, or None."""
    columns = getattr(X, "columns", None)
    if columns is None:
        return None
    names = tuple(columns)
    if not names or not all(isinstance(name, str) for name in names):
        return None
    return tuple(map(str, names))


def feature_matrix(X: ArrayLike, name: str, *, mixed: bool = False) -> np.ndarray:
    """Check matrix shape without learning categories or coercing mixed rows to strings."""
    if isinstance(X, torch.Tensor):
        X = X.detach().cpu().numpy()
    if hasattr(X, "toarray"):  # a SciPy sparse matrix or array
        raise TypeError(
            f"{name} is sparse, and sparse input is not supported; "
            f"convert it with {name}.toarray() if it fits in memory."
        )
    array = np.asarray(X, dtype=object if mixed else None)
    if array.ndim != 2:
        hint = (
            " Reshape your data with X.reshape(-1, 1) for one feature or X.reshape(1, -1) "
            "for one row."
            if array.ndim == 1
            else ""
        )
        raise ValueError(
            f"{name} must be a matrix of shape (rows, features); got shape {array.shape}.{hint}"
        )
    for axis, what in enumerate(("sample", "feature")):
        if array.shape[axis] == 0:
            raise ValueError(
                f"{name} has 0 {what}(s) (shape={array.shape}) while a minimum of 1 is required."
            )
    return array


def features(X: ArrayLike, n_features: int | None = None, name: str = "X") -> torch.Tensor:
    """Convert a finite numeric matrix to a CPU float64 tensor.

    Conversion is float64, not float32, so that large-offset predictors such as
    unix timestamps keep their distinctions: 1700000001 and 1700000002 collapse
    to one float32 value. Centering and scaling happen in this precision; the
    model casts only the standardized values down to its parameter dtype.
    """
    array = feature_matrix(X, name)
    if array.dtype.kind == "c":
        raise ValueError(f"{name} contains complex numbers. Complex data not supported.")
    if array.dtype.kind == "O":  # numbers stored as objects convert; text does not
        try:
            array = array.astype(np.float64)
        except ValueError:
            pass  # text, reported below as a categorical predictor
        except TypeError as error:
            raise TypeError(
                f"{name} contains values that are neither numbers nor text ({error})."
            ) from error
    if array.dtype.kind not in "biuf":
        raise ValueError(
            f"Encode categorical predictors in {name} as numeric columns first, "
            "or use categorical_features."
        )
    # torch rejects negative strides, as in X[::-1]; copy only when needed.
    tensor = torch.tensor(np.ascontiguousarray(array), dtype=torch.float64)
    if not torch.isfinite(tensor).all():
        raise ValueError(
            f"{name} must contain finite values, without NaN or inf; "
            "handle missing predictors first."
        )
    if n_features is not None and tensor.shape[1] != n_features:
        raise ValueError(f"Expected {n_features} features in {name}, got {tensor.shape[1]}.")
    return tensor


def weights(sample_weight: ArrayLike, n_rows: int, name: str = "sample_weight") -> torch.Tensor:
    """Validate one finite, nonnegative weight per row, with a positive total.

    Weights are relative: multiplying them all by a constant changes nothing.
    """
    if isinstance(sample_weight, torch.Tensor):
        sample_weight = sample_weight.detach().cpu().numpy()
    array = np.asarray(sample_weight)
    if array.ndim != 1 or len(array) != n_rows:
        raise ValueError(
            f"{name} must be a vector with one weight per row; "
            f"got shape {array.shape} for {n_rows} rows."
        )
    if array.dtype.kind not in "biuf":
        raise ValueError(f"{name} must be numeric.")
    tensor = torch.tensor(np.ascontiguousarray(array), dtype=torch.float64)
    if not torch.isfinite(tensor).all() or (tensor < 0).any():
        raise ValueError(f"{name} must be finite and nonnegative.")
    if not tensor.sum() > 0:
        raise ValueError(f"{name} must not be all zero; it needs a positive total.")
    return tensor


def class_order(classes: Sequence[Label] | ArrayLike, minimum: int = 2) -> tuple[Label, ...]:
    """Require a known, unique sequence of either string or integer labels.

    A model needs at least two categories; `minimum` lowers that for callers,
    such as the splitter, that also accept a single one.

    Element types are checked by value rather than by NumPy dtype, so an object
    array of strings is as acceptable as a fixed-width one. Booleans are not
    integer labels here; mixed string/integer sequences are rejected.

    NumPy scalars (``np.int64``, ``np.str_``) are converted to the equivalent
    Python values. ``sorted(set(y))`` on a NumPy array yields such scalars, and a
    checkpoint holding them could not be reopened by ``torch.load`` with
    ``weights_only=True``.
    """
    message = (
        "classes must be at least two ordered string or integer labels."
        if minimum >= 2
        else "classes must be a sequence of string or integer labels."
    )
    array = np.asarray(classes, dtype=object)
    if array.ndim != 1 or len(array) < max(minimum, 1):
        raise ValueError(message)
    values = tuple(
        value.item() if isinstance(value, np.generic) else value for value in array.tolist()
    )
    strings = all(isinstance(value, str) for value in values)
    integers = all(isinstance(value, int) and not isinstance(value, bool) for value in values)
    if not (strings or integers):
        raise ValueError(message)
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
