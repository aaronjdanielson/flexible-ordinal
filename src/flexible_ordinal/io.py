"""Prediction checkpoints: network, head, scaling, and category order together.

Format 3 adds the configurable MLP, gates, embedding tables and raw vocabularies.
Format 2 records the head name and options alongside the feature architecture.
Format 1 files are migrated explicitly: v0.1.0 stored one `score_net` Sequential
whose final Linear is now the proportional-odds head's score layer, so the keys
are remapped rather than merely relabeled with a new version number.
"""

from __future__ import annotations

import os
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

from .categorical import CategoryEncoder
from .data import class_order
from .model import OrdinalModel
from .predict import Predictor

FORMAT_VERSION = 3


def _dtype_from_name(name):
    """Resolve a stored dtype name, so a float64 model does not reload as float32."""
    dtype = getattr(torch, name.removeprefix("torch."), None)
    if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
        raise ValueError(f"Unsupported checkpoint dtype {name!r}.")
    return dtype


def save(predictor: Predictor, path: str | os.PathLike[str]) -> None:
    """Write a prediction checkpoint; optimizer state is intentionally not included.

    The file holds the architecture, head, weights, parameter dtype, feature
    scaling, categorical vocabularies and outcome class order.
    Parent directories are created as needed.

    Raises
    ------
    ValueError
        The model is not the built-in architecture its settings describe, for
        example because its feature network was replaced. `load` rebuilds the
        network from those settings, so such a checkpoint would reload as a
        different model.
    """
    model = predictor.model
    _check_rebuildable(model)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": FORMAT_VERSION,
            "n_features": model.n_features,
            "n_classes": model.n_classes,
            "hidden_dims": list(model.hidden_dims),
            "mlp": _architecture(model),
            "encoder": asdict(predictor.encoder) if predictor.encoder is not None else None,
            "head": model.head_name,
            "head_options": dict(model.head_options),
            "dtype": str(model.parameter_dtype),
            # Plain Python labels only: weights_only loading rejects NumPy scalars.
            "classes": list(class_order(predictor.classes)),
            "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        },
        path,
    )


def _check_rebuildable(model: OrdinalModel) -> None:
    """Refuse a model that `load` could not rebuild from its recorded settings.

    A checkpoint stores settings and weights, not code. A replaced feature
    network or head, or an OrdinalModel subclass, would otherwise reload as the
    built-in modules: matching weights could even load without error while the
    predictions changed (ReLU replaced by SiLU, say).
    """
    # On the meta device the reference allocates no memory and draws no random numbers.
    with torch.device("meta"):
        reference = OrdinalModel(
            model.n_features,
            model.n_classes,
            model.hidden_dims,
            head=model.head_name,
            head_options=model.head_options,
            **_architecture(model),
        )

    def layout(module: torch.nn.Module) -> list[tuple[str, type, str, list[tuple[str, tuple]]]]:
        """Each submodule's name, type, and settings, with the shapes of its own tensors.

        The settings (``extra_repr``) catch changes that leave every tensor shape
        alone, such as a dropout rate or a LeakyReLU slope.
        """
        rows = []
        for name, child in module.named_modules():
            own = [*child.named_parameters(recurse=False), *child.named_buffers(recurse=False)]
            shapes = sorted((key, tuple(value.shape)) for key, value in own)
            rows.append((name, type(child), child.extra_repr(), shapes))
        return rows

    if type(model) is not OrdinalModel or layout(model) != layout(reference):
        raise ValueError(
            "save() records the built-in architecture (hidden_dims and head) and load() "
            "rebuilds it, but this model's modules differ from it, for example a replaced "
            "feature_net, so the checkpoint would reload as a different network. Save a "
            "custom model with torch.save(model.state_dict()) and rebuild it in code "
            "before loading the weights."
        )


def _architecture(model: OrdinalModel) -> dict[str, Any]:
    """The feature-network settings `save` records and `load` passes back to OrdinalModel."""
    return {
        "activation": model.activation,
        "normalization": model.normalization,
        "dropout": model.dropout,
        "residual": model.residual,
        "feature_gates": model.feature_gates,
        "embeddings": model.embeddings,
    }


def _migrate_v1(checkpoint):
    """Rewrite a v0.1.0 checkpoint into the format-2 layout.

    v1 keys are score_net.{0,2,...,2L}.{weight,bias} for L hidden layers. Indices
    below 2L are the shared feature network; index 2L is the head's score layer.
    """
    hidden_dims = list(checkpoint["hidden_dims"])
    final_index = 2 * len(hidden_dims)
    state = {}
    for key, value in checkpoint["state_dict"].items():
        if key == "raw_gaps":
            state["head.raw_gaps"] = value
        elif key.startswith("score_net."):
            _, index, parameter = key.split(".")
            if int(index) == final_index:
                state[f"head.score.{parameter}"] = value
            else:
                state[f"feature_net.{index}.{parameter}"] = value
        else:
            state[key] = value  # feature_mean, feature_scale
    return {
        **checkpoint,
        "format_version": 2,
        "head": "proportional_odds",
        "head_options": {},
        "dtype": "torch.float32",  # v0.1.0 always built float32 parameters
        "state_dict": state,
    }


def load(path: str | os.PathLike[str]) -> Predictor:
    """Restore a `Predictor` on CPU from a checkpoint written by `save`.

    Reads formats 1, 2 and 3 with ``torch.load(weights_only=True)``. The two
    earlier formats always use the original SiLU architecture.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    version = checkpoint["format_version"]
    if version == 1:
        checkpoint = _migrate_v1(checkpoint)
    elif version not in (2, FORMAT_VERSION):
        raise ValueError(f"Unsupported checkpoint format {version!r}.")
    mlp = checkpoint["mlp"] if version == FORMAT_VERSION else {}
    raw_encoder = checkpoint["encoder"] if version == FORMAT_VERSION else None
    encoder = CategoryEncoder(**raw_encoder) if raw_encoder is not None else None
    with torch.random.fork_rng(devices=[]):
        model = OrdinalModel(
            checkpoint["n_features"],
            checkpoint["n_classes"],
            checkpoint["hidden_dims"],
            head=checkpoint["head"],
            head_options=checkpoint["head_options"],
            # A format-2 file written elsewhere may predate the dtype key;
            # v0.1.0 always built float32 parameters, so that is the fallback.
            dtype=_dtype_from_name(checkpoint.get("dtype", "torch.float32")),
            **mlp,
        )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return Predictor(model, tuple(checkpoint["classes"]), encoder)
