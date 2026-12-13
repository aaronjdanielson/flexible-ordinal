"""Build the hidden layers and validate the tabular input layout."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from numbers import Integral, Real

from torch import Tensor, nn

_ACTIVATIONS: dict[str, type[nn.Module]] = {
    "silu": nn.SiLU,
    "relu": nn.ReLU,
    "gelu": nn.GELU,
    "tanh": nn.Tanh,
    "elu": nn.ELU,
    "leaky_relu": nn.LeakyReLU,
    "identity": nn.Identity,
}


def checked_integer(value: object, name: str, minimum: int = 1) -> int:
    """Keep NumPy integer inputs checkpoint-safe without truncating fractional widths."""
    if isinstance(value, bool) or not isinstance(value, Integral) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}.")
    return int(value)


def hidden_widths(hidden_dims: int | Sequence[int], n_layers: int | None) -> tuple[int, ...]:
    """Expand a constant width or check the depth of an explicit architecture."""
    if n_layers is not None:
        n_layers = checked_integer(n_layers, "n_layers", minimum=0)
    if isinstance(hidden_dims, (int, Integral)):
        return (checked_integer(hidden_dims, "hidden_dims"),) * (
            1 if n_layers is None else n_layers
        )
    if isinstance(hidden_dims, (str, bytes)):
        raise ValueError("hidden_dims must be an integer or a sequence of widths.")
    try:
        widths = tuple(checked_integer(width, "hidden_dims") for width in hidden_dims)
    except TypeError as error:
        raise ValueError("hidden_dims must be an integer or a sequence of widths.") from error
    if n_layers is not None and n_layers != len(widths):
        if widths == (32, 32):  # n_layers alone changes the depth at the default width.
            return (32,) * n_layers
        raise ValueError("n_layers must match len(hidden_dims) when supplying explicit widths.")
    return widths


def _column(index: object, n_features: int, name: str) -> int:
    column = checked_integer(index, f"{name} column", minimum=0)
    if column >= n_features:
        raise ValueError(f"{name} column {column} is out of range for {n_features} features.")
    return column


def embedding_specs(
    embeddings: Mapping[int, tuple[int, int]] | None, n_features: int
) -> dict[int, tuple[int, int]]:
    """Normalize specifications in column order, including NumPy integer metadata."""
    if embeddings is None:
        return {}
    if not isinstance(embeddings, Mapping):
        raise ValueError("embeddings must map columns to (number of levels, embedding width).")
    specs = {}
    for index, spec in embeddings.items():
        column = _column(index, n_features, "embeddings")
        try:
            count, width = spec
        except (TypeError, ValueError) as error:
            raise ValueError(f"embeddings[{column}] must be a (levels, width) pair.") from error
        specs[column] = (
            checked_integer(count, "embedding levels"),
            checked_integer(width, "embedding width"),
        )
    return dict(sorted(specs.items()))


def gate_columns(feature_gates: bool | Sequence[int], n_features: int) -> tuple[int, ...]:
    """Keep the caller's column order so gate coefficients have a stable index."""
    if isinstance(feature_gates, bool):
        return tuple(range(n_features)) if feature_gates else ()
    if isinstance(feature_gates, str):
        raise ValueError("feature_gates must be a boolean or a sequence of indices.")
    try:
        columns = tuple(_column(i, n_features, "feature_gates") for i in feature_gates)
    except TypeError as error:
        raise ValueError("feature_gates must be a boolean or a sequence of indices.") from error
    if len(set(columns)) != len(columns):
        raise ValueError("feature_gates cannot contain duplicate column indices.")
    return columns


class _ResidualBlock(nn.Module):
    """Add a shortcut around one hidden layer, including its optional dropout."""

    def __init__(self, in_width: int, out_width: int, branch: nn.Sequential) -> None:
        super().__init__()
        self.branch = branch
        self.skip = (
            nn.Identity() if in_width == out_width else nn.Linear(in_width, out_width, bias=False)
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.skip(x) + self.branch(x)


def make_mlp(
    width: int,
    hidden_dims: tuple[int, ...],
    normalization: str | None,
    activation: str,
    dropout: float,
    residual: bool = False,
) -> nn.Sequential:
    """Keep the original flat Sequential indices when residual connections are off."""
    if not isinstance(activation, str) or activation not in _ACTIVATIONS:
        raise ValueError(f"Unknown activation {activation!r}. Choose from {sorted(_ACTIVATIONS)}.")
    if normalization is not None and (
        not isinstance(normalization, str) or normalization not in ("layernorm", "batchnorm")
    ):
        raise ValueError("normalization must be None, 'layernorm' or 'batchnorm'.")
    if isinstance(dropout, bool) or not isinstance(dropout, Real) or not 0 <= dropout < 1:
        raise ValueError("dropout must be a real number in [0, 1).")
    if not isinstance(residual, bool):
        raise ValueError("residual must be a boolean.")
    if not hidden_dims and (normalization or dropout or residual):
        raise ValueError("normalization, dropout and residual require at least one hidden layer.")

    layers: list[nn.Module] = []
    for next_width in hidden_dims:
        branch: list[nn.Module] = [nn.Linear(width, next_width)]
        if normalization == "layernorm":
            branch.append(nn.LayerNorm(next_width))
        elif normalization == "batchnorm":
            branch.append(nn.BatchNorm1d(next_width))
        branch.append(_ACTIVATIONS[activation]())
        if dropout:
            branch.append(nn.Dropout(float(dropout)))
        if residual:
            layers.append(_ResidualBlock(width, next_width, nn.Sequential(*branch)))
        else:
            layers.extend(branch)
        width = next_width
    return nn.Sequential(*layers)
