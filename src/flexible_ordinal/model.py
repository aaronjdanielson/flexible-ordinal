"""A scaler, a shared feature network, and one probability head.

`OrdinalModel` keeps its public name and its default behavior: with
head="proportional_odds" it is the nonlinear ordered-logistic model of v0.1.0.
forward(X) returns normalized log probabilities, not raw logits.

Layers are constructed feature-network-first, then head, which is the same order
in which v0.1.0 drew its parameters. A given seed therefore still reproduces the
v0.1.0 proportional-odds model exactly.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, cast

import torch
from torch import nn

from . import heads
from ._encoder import Encoder, check_output, make_encoder, module_layout
from .heads import make_head
from .mlp import checked_integer, embedding_specs, gate_columns, hidden_widths, make_mlp


class OrdinalModel(nn.Module):
    """Scaled features, a shared encoder, and a head returning category log probabilities.

    With ``hidden_dims=()`` the head acts directly on the encoded inputs.
    Numeric inputs and proportional odds give a linear ordered-logistic baseline.
    Input scaling is stored as buffers and fitted only on the training rows.

    Supply explicit hidden widths or repeat one integer width with ``n_layers``.
    Each hidden layer uses a linear transformation, optional normalization
    (``"layernorm"`` or ``"batchnorm"``), the activation and optional dropout.
    With ``residual=True``, add the layer input after dropout, using a learned
    bias-free linear projection when input and output widths differ.

    ``encoder`` replaces the MLP. Supply a torch.nn.Module template or a factory
    accepting the width after embedding. Each model gets a private module.
    Its forward method must return one fixed-width floating vector per row.

    ``embeddings`` maps input column indices to (number of levels, embedding
    width). For K known levels, pass integer codes 0 through K-1. Code K
    returns the reserved zero vector. Each embedding replaces its column in
    place. Only continuous columns are standardized.

    ``feature_gates=True`` learns one global sigmoid multiplier per original
    feature. A sequence selects individual columns. A categorical feature
    has one multiplier for the entire embedding. The initial multiplier is
    0.5 and ``gate_logits.sigmoid()`` follows ``feature_gates`` order.
    """

    # Registered as buffers in __init__; declared here so type checkers see tensors.
    feature_mean: torch.Tensor
    feature_scale: torch.Tensor
    _gate_index: torch.Tensor

    def __init__(
        self,
        n_features: int,
        n_classes: int,
        hidden_dims: int | Sequence[int] = (32, 32),
        head: str = "proportional_odds",
        head_options: Mapping[str, Any] | None = None,
        dtype: torch.dtype | None = None,
        *,
        encoder: Encoder | None = None,
        n_layers: int | None = None,
        normalization: str | None = None,
        activation: str = "silu",
        dropout: float = 0.0,
        residual: bool = False,
        feature_gates: bool | Sequence[int] = False,
        embeddings: Mapping[int, tuple[int, int]] | None = None,
    ) -> None:
        super().__init__()
        # Plain Python values, whatever the caller passed (np.int64, np.str_, an
        # array of widths): `save` stores them, and weights-only loading rejects
        # NumPy objects. checked_integer also refuses fractional sizes.
        self.n_features = checked_integer(n_features, "n_features")
        self.n_classes = checked_integer(n_classes, "n_classes", minimum=2)
        self.hidden_dims = hidden_widths(hidden_dims, n_layers)
        self.head_name = str(head)
        self.head_options = {str(key): value for key, value in (head_options or {}).items()}
        self.embeddings = embedding_specs(embeddings, self.n_features)
        self.feature_gates = gate_columns(feature_gates, self.n_features)

        self.embedding_layers = nn.ModuleDict(
            {
                str(index): nn.Embedding(levels + 1, dim, padding_idx=levels)
                for index, (levels, dim) in self.embeddings.items()
            }
        )
        self.gate_logits = (
            nn.Parameter(torch.zeros(len(self.feature_gates))) if self.feature_gates else None
        )
        if self.feature_gates:
            # A final constant multiplier handles unselected inputs. Each
            # embedding component indexes the same gate as its source feature.
            offsets = {column: i for i, column in enumerate(self.feature_gates)}
            indices = [
                offsets.get(column, len(offsets))
                for column in range(self.n_features)
                for _ in range(self.embeddings.get(column, (0, 1))[1])
            ]
            self.register_buffer("_gate_index", torch.tensor(indices), persistent=False)

        width = self.n_features + sum(dim - 1 for _, dim in self.embeddings.values())
        self.custom_encoder = encoder is not None
        self.feature_net: nn.Module
        if encoder is None:
            self.feature_net = make_mlp(
                width, self.hidden_dims, normalization, activation, dropout, residual
            )
            self.output_width = self.hidden_dims[-1] if self.hidden_dims else width
        else:
            if (
                self.hidden_dims != (32, 32)
                or n_layers is not None
                or normalization is not None
                or activation != "silu"
                or dropout != 0.0
                or residual is not False
            ):
                raise ValueError(
                    "encoder replaces the MLP. Leave hidden_dims, n_layers, normalization, "
                    "activation, dropout and residual at their defaults."
                )
            self.hidden_dims = ()
            self.feature_net, self.output_width = make_encoder(encoder, width, dtype)
        self.normalization = None if normalization is None else str(normalization)
        self.activation = str(activation)
        self.dropout = float(dropout)
        self.residual = residual
        self.head = make_head(
            self.head_name, self.output_width, self.n_classes, **self.head_options
        )
        if dtype is not None:
            self.to(dtype)

        # Scaling statistics stay in float64 regardless of the parameter dtype:
        # they are registered after any cast above, so centering keeps the
        # precision that `data.features` preserved.
        self.register_buffer("feature_mean", torch.zeros(self.n_features, dtype=torch.float64))
        self.register_buffer("feature_scale", torch.ones(self.n_features, dtype=torch.float64))

        # No user code or factory is retained for reconstruction. Keep a
        # structural snapshot so save() can detect later replacements.
        self._custom_layout = module_layout(self) if self.custom_encoder else None

    @property
    def cutpoints(self) -> torch.Tensor:
        """Global cutpoints; only heads that define them have this property."""
        return cast(torch.Tensor, self.head.cutpoints)

    def __getattr__(self, name: str) -> torch.Tensor | nn.Module:
        # A property raising AttributeError falls through to nn.Module.__getattr__,
        # which would replace the explanation with a generic message. hasattr()
        # still reports False, which is the contract generic code should rely on.
        if name == "cutpoints":
            head = self.__dict__.get("head_name", "selected")
            raise AttributeError(f"The {head!r} head has no global cutpoints.")
        return super().__getattr__(name)

    @property
    def parameter_dtype(self) -> torch.dtype:
        """The dtype of the network parameters, which need not be the buffer dtype."""
        return next(self.parameters()).dtype

    def _numeric(self, X: torch.Tensor, start: int, stop: int) -> torch.Tensor:
        # Center in float64 to preserve differences between large-offset values.
        mean = self.feature_mean[start:stop].double()
        scale = self.feature_scale[start:stop].double()
        return ((X[:, start:stop].double() - mean) / scale).to(self.parameter_dtype)

    def shared_features(self, X: torch.Tensor) -> torch.Tensor:
        """Encode, optionally gate, then transform an (n, n_features) matrix."""
        if X.ndim != 2 or X.shape[1] != self.n_features:
            raise ValueError(f"Expected a matrix with {self.n_features} features.")
        parts = []
        start = 0
        for column, (levels, _) in self.embeddings.items():
            if start < column:
                parts.append(self._numeric(X, start, column))
            values = X[:, column]
            codes = values.long()
            if not ((codes == values) & (codes >= 0) & (codes <= levels)).all():
                raise ValueError(
                    f"Embedding column {column} requires integer codes 0 through {levels} "
                    f"({levels} means unknown)."
                )
            parts.append(self.embedding_layers[str(column)](codes))
            start = column + 1
        if start < self.n_features:
            parts.append(self._numeric(X, start, self.n_features))
        encoded = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
        if self.gate_logits is not None:
            weights = torch.cat([self.gate_logits.sigmoid(), self.gate_logits.new_ones(1)])
            encoded = encoded * weights[self._gate_index]
        result = self.feature_net(encoded)
        if self.custom_encoder:
            return check_output(result, X.shape[0], self.output_width).to(self.parameter_dtype)
        return result

    def latent_score(self, X: torch.Tensor) -> torch.Tensor:
        """Shared scalar score; only heads that define one have this method."""
        score = getattr(self.head, "latent_score", None)
        if score is None:
            raise AttributeError(f"The {self.head_name!r} head has no shared scalar score.")
        return score(self.shared_features(X))

    def forward(self, X: torch.Tensor) -> torch.Tensor:
        """Return (rows, K) normalized category log probabilities.

        The proportional-odds and softmax heads return the parameter dtype; the
        other heads return float64, because they accumulate log probabilities
        along the category ranks. `torch.nn.functional.nll_loss` accepts both.
        """
        return self.head(self.shared_features(X))


# Re-exported for code written against v0.1.0, when these lived in this module.
# Bound after the class so the module names never shadow `OrdinalModel.cutpoints`.
cutpoints = heads.cutpoints
ordered_log_probs = heads.ordered_log_probs
