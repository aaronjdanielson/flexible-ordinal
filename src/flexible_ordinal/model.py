"""A scaler, a shared feature network, and one probability head.

`OrdinalModel` keeps its public name and its default behavior: with
head="proportional_odds" it is the nonlinear ordered-logistic model of v0.1.0.
forward(X) returns normalized log probabilities, not raw logits.

Layers are constructed feature-network-first, then head, which is the same order
in which v0.1.0 drew its parameters. A given seed therefore still reproduces the
v0.1.0 proportional-odds model exactly.
"""

import torch
from torch import nn

from .heads import cutpoints, make_head, ordered_log_probs  # noqa: F401  (re-exported)


class OrdinalModel(nn.Module):
    """Scaled features, a shared MLP, and a head returning category log probabilities.

    hidden_dims=() gives a head applied directly to the scaled inputs, which for
    the proportional-odds head is a linear ordered-logistic baseline.
    Input scaling is stored as buffers and fitted only on the training rows.
    """

    def __init__(
        self, n_features, n_classes, hidden_dims=(32, 32),
        head="proportional_odds", head_options=None, dtype=None,
    ):
        super().__init__()
        if n_features < 1 or n_classes < 2 or any(width < 1 for width in hidden_dims):
            raise ValueError("Require positive feature/hidden sizes and at least two classes.")
        self.n_features = n_features
        self.n_classes = n_classes
        self.hidden_dims = tuple(hidden_dims)
        self.head_name = head
        self.head_options = dict(head_options or {})

        layers = []
        width = n_features
        for next_width in self.hidden_dims:
            layers.extend([nn.Linear(width, next_width), nn.SiLU()])
            width = next_width
        self.feature_net = nn.Sequential(*layers)
        self.head = make_head(head, width, n_classes, **self.head_options)
        if dtype is not None:
            self.feature_net.to(dtype)
            self.head.to(dtype)

        # Scaling statistics stay in float64 regardless of the parameter dtype:
        # they are registered after any cast above, so centering keeps the
        # precision that `data.features` preserved.
        self.register_buffer("feature_mean", torch.zeros(n_features, dtype=torch.float64))
        self.register_buffer("feature_scale", torch.ones(n_features, dtype=torch.float64))

    @property
    def cutpoints(self):
        """Global cutpoints; only heads that define them have this property."""
        return self.head.cutpoints

    def __getattr__(self, name):
        # A property raising AttributeError falls through to nn.Module.__getattr__,
        # which would replace the explanation with a generic message. hasattr()
        # still reports False, which is the contract generic code should rely on.
        if name == "cutpoints":
            head = self.__dict__.get("head_name", "selected")
            raise AttributeError(f"The {head!r} head has no global cutpoints.")
        return super().__getattr__(name)

    @property
    def parameter_dtype(self):
        """The dtype of the network parameters, which need not be the buffer dtype."""
        return next(self.parameters()).dtype

    def shared_features(self, X):
        # Center and scale in float64, then cast: after centering the values are
        # small and well conditioned, so the downcast costs no distinctions.
        standardized = (
            X.to(torch.float64) - self.feature_mean.to(torch.float64)
        ) / self.feature_scale.to(torch.float64)
        return self.feature_net(standardized.to(self.parameter_dtype))

    def latent_score(self, X):
        """Shared scalar score; only heads that define one have this method."""
        if not hasattr(self.head, "latent_score"):
            raise AttributeError(f"The {self.head_name!r} head has no shared scalar score.")
        return self.head.latent_score(self.shared_features(X))

    def forward(self, X):
        return self.head(self.shared_features(X))
