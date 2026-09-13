"""Input validation and explicit ordinal-label encoding. No inferred ordering."""

import numpy as np
import torch


def features(X, n_features=None):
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
        raise ValueError("X must be a nonempty matrix of shape (rows, features).")
    if array.dtype.kind not in "biuf":
        raise ValueError("Encode categorical predictors as numeric columns first.")
    tensor = torch.tensor(array, dtype=torch.float64)
    if not torch.isfinite(tensor).all():
        raise ValueError("X must contain finite values; handle missing predictors first.")
    if n_features is not None and tensor.shape[1] != n_features:
        raise ValueError(f"Expected {n_features} features, got {tensor.shape[1]}.")
    return tensor


def class_order(classes):
    """Require a known, unique sequence of either string or integer labels.

    Element types are checked by value rather than by NumPy dtype, so an object
    array of strings is as acceptable as a fixed-width one. Booleans are not
    integer labels here; mixed string/integer sequences are rejected.
    """
    array = np.asarray(classes, dtype=object)
    if array.ndim != 1 or len(array) < 2:
        raise ValueError("classes must be at least two ordered string or integer labels.")
    values = tuple(array.tolist())
    strings = all(isinstance(value, str) for value in values)
    integers = all(
        isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))
        for value in values
    )
    if not (strings or integers):
        raise ValueError("classes must be at least two ordered string or integer labels.")
    if len(set(values)) != len(values):
        raise ValueError("classes must be unique and listed from lowest to highest.")
    return values


def labels(y, classes, n_rows):
    """Map labels to zero-based positions in the supplied category order."""
    if isinstance(y, torch.Tensor):
        y = y.detach().cpu().numpy()
    array = np.asarray(y)
    if array.ndim != 1 or len(array) != n_rows:
        raise ValueError("y must be a vector with one label per row of X.")
    lookup = {value: rank for rank, value in enumerate(classes)}
    try:
        ranks = [lookup[value] for value in array.tolist()]
    except (KeyError, TypeError) as error:
        raise ValueError("Every target must be present in the supplied classes.") from error
    return torch.tensor(ranks, dtype=torch.long)
