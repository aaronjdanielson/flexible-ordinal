"""Training-only vocabularies for embedding tables and named feature selection."""

from __future__ import annotations

import numbers
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
import torch
from numpy.typing import ArrayLike

from .data import Label, feature_matrix, feature_names, features


def _column(key: int | str, names: tuple[str, ...] | None, size: int, option: str) -> int:
    if isinstance(key, str):
        if names is None:
            raise ValueError(f"{option} needs a DataFrame with string column names for {key!r}.")
        if names.count(key) != 1:
            raise ValueError(f"{option} requires exactly one column named {key!r}.")
        return names.index(key)
    if isinstance(key, numbers.Integral) and not isinstance(key, bool) and 0 <= key < size:
        return int(key)
    raise ValueError(f"{option} column {key!r} must be a name or an index from 0 to {size - 1}.")


def _category(value: object, col: int, name: str) -> Label:
    """Normalize NumPy scalars, including whole-number IDs in float feature matrices."""
    if isinstance(value, str):
        return str(value)
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real) and float(value).is_integer():
        return int(float(value))
    raise ValueError(
        f"Categorical column {col} of {name} needs strings or integer codes without missing "
        f"values. Got {value!r}."
    )


@dataclass
class CategoryEncoder:
    """Keep the input column order and map training levels to embedding rows."""

    n_features: int
    names: tuple[str, ...] | None
    widths: dict[int, int]
    codes: dict[int, dict[Label, int]]

    @property
    def embeddings(self) -> dict[int, tuple[int, int]]:
        return {col: (len(self.codes[col]), width) for col, width in self.widths.items()}

    def transform(self, X: ArrayLike, name: str = "X") -> torch.Tensor:
        """Encode raw labels in a fresh array so callers' DataFrames remain untouched."""
        names = feature_names(X)
        if self.names is not None and names is not None and self.names != names:
            raise ValueError(
                f"The feature names differ from those seen in fit. Expected {self.names}."
            )
        if not self.codes:
            return features(X, self.n_features, name=name)
        values = feature_matrix(X, name, mixed=True)
        if values.shape[1] != self.n_features:
            raise ValueError(
                f"Expected {self.n_features} features in {name}, got {values.shape[1]}."
            )
        encoded = values.copy()
        for col, lookup in self.codes.items():
            unknown = len(lookup)
            encoded[:, col] = [lookup.get(_category(v, col, name), unknown) for v in values[:, col]]
        return features(encoded, name=name)


def prepare_inputs(
    X_train: ArrayLike,
    X_valid: ArrayLike,
    categorical_features: Mapping[int | str, int] | None,
    feature_gates: bool | Sequence[int | str],
) -> tuple[torch.Tensor, torch.Tensor, CategoryEncoder | None, bool | tuple[int, ...]]:
    """Resolve raw columns and learn any mappings after the validation split."""
    if categorical_features is not None and not isinstance(categorical_features, Mapping):
        raise ValueError("categorical_features must map columns to embedding widths.")
    names = feature_names(X_train)
    categories = None
    if categorical_features:
        train = feature_matrix(X_train, "X_train", mixed=True)
        widths: dict[int, int] = {}
        codes: dict[int, dict[Label, int]] = {}
        for key, width in categorical_features.items():
            col = _column(key, names, train.shape[1], "categorical_features")
            if col in widths:
                raise ValueError(f"categorical_features specifies column {col} more than once.")
            if not isinstance(width, numbers.Integral) or isinstance(width, bool) or width < 1:
                raise ValueError(f"Embedding width for {key!r} must be a positive integer.")
            widths[col] = int(width)
            levels = dict.fromkeys(_category(v, col, "X_train") for v in train[:, col])
            codes[col] = {v: i for i, v in enumerate(levels)}
        categories = CategoryEncoder(train.shape[1], names, widths, codes)
        X = categories.transform(train, "X_train")
        V = categories.transform(X_valid, "X_valid")
    else:
        X = features(X_train, name="X_train")
        if names is not None and feature_gates is not False:
            # A named gate must continue to act on its intended numeric column
            # when the predictor is saved and later used without the estimator.
            categories = CategoryEncoder(X.shape[1], names, {}, {})
            V = categories.transform(X_valid, "X_valid")
        else:
            V = features(X_valid, X.shape[1], name="X_valid")

    if isinstance(feature_gates, bool):
        return X, V, categories, feature_gates
    if isinstance(feature_gates, str) or not isinstance(feature_gates, (Sequence, np.ndarray)):
        raise ValueError("feature_gates must be a boolean or a sequence of columns.")
    gates = tuple(_column(key, names, X.shape[1], "feature_gates") for key in feature_gates)
    return X, V, categories, gates
