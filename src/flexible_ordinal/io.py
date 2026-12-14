"""Prediction checkpoints: network, head, scaling, and category order together.

Format 3 adds the configurable MLP, gates, embedding tables and raw vocabularies.
For a custom encoder it stores the module layout and weights; the caller
supplies the module's code when loading. A fitted head posterior, if any,
is stored beside the weights.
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

from ._encoder import Encoder, module_layout
from .categorical import CategoryEncoder
from .data import class_order
from .laplace import HeadPosterior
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
    scaling, categorical vocabularies, outcome class order and any fitted head
    posterior: tensors and plain metadata only. For a custom encoder it records
    the module's layout but not its code, so `load` needs the same module or
    factory again. Parent directories are created as needed.

    Raises
    ------
    ValueError
        The model's modules differ from those it was built with, for example
        because its feature network was replaced after construction, or a
        module keeps non-tensor extra state.
    """
    model = predictor.model
    _check_rebuildable(model)
    if predictor.posterior is not None:
        predictor.posterior.check_head(model.head)
    state = model.state_dict()
    if any(not isinstance(value, torch.Tensor) for value in state.values()):
        raise ValueError(
            "save() requires tensor state. Custom non-tensor extra state is unsupported."
        )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": FORMAT_VERSION,
            # None for the built-in MLP, which load() rebuilds from the settings below.
            "custom_layout": model._custom_layout,
            "posterior": asdict(predictor.posterior) if predictor.posterior is not None else None,
            "n_features": model.n_features,
            "n_classes": model.n_classes,
            "hidden_dims": list(model.hidden_dims),
            "mlp": _architecture(model),
            "categories": (
                asdict(predictor.categories) if predictor.categories is not None else None
            ),
            "head": model.head_name,
            "head_options": dict(model.head_options),
            "dtype": str(model.parameter_dtype),
            # Plain Python labels only: weights_only loading rejects NumPy scalars.
            "classes": list(class_order(predictor.classes)),
            "state_dict": {key: value.detach().cpu() for key, value in state.items()},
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
    if model.custom_encoder:
        expected = model._custom_layout
    else:
        # A built-in reference on the meta device allocates no parameter storage.
        with torch.device("meta"):
            reference = OrdinalModel(
                model.n_features,
                model.n_classes,
                model.hidden_dims,
                head=model.head_name,
                head_options=model.head_options,
                **_architecture(model),
            )
        expected = module_layout(reference)
    if type(model) is not OrdinalModel or module_layout(model) != expected:
        raise ValueError(
            "The model's modules differ from its recorded architecture, so the checkpoint "
            "would reload as a different network. Pass encoder= when constructing the "
            "model instead of replacing feature_net later."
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


def load(path: str | os.PathLike[str], *, encoder: Encoder | None = None) -> Predictor:
    """Restore a `Predictor` on CPU from a checkpoint written by `save`.

    Reads formats 1, 2 and 3 with ``torch.load(weights_only=True)``. The two
    earlier formats always use the original SiLU architecture. A saved head
    posterior is restored as `Predictor.posterior`.

    Parameters
    ----------
    path : str or os.PathLike
        The checkpoint file.
    encoder : torch.nn.Module or callable, optional
        Required for a model fitted with a custom encoder, and refused
        otherwise: the same module template or factory that built it. Its
        layout is checked against the checkpoint, but not its forward code,
        which must compute what it did when the model was saved.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    version = checkpoint["format_version"]
    if version == 1:
        checkpoint = _migrate_v1(checkpoint)
    elif version not in (2, FORMAT_VERSION):
        raise ValueError(f"Unsupported checkpoint format {version!r}.")
    custom_layout = checkpoint.get("custom_layout")
    if custom_layout is not None and encoder is None:
        raise ValueError(
            "This checkpoint holds a custom encoder; pass the module or factory that "
            "built it as load(path, encoder=...)."
        )
    if custom_layout is None and encoder is not None:
        raise ValueError("This checkpoint uses the built-in MLP; omit encoder= when loading it.")

    options = dict(checkpoint["mlp"]) if version == FORMAT_VERSION else {}
    if encoder is None:
        options["hidden_dims"] = checkpoint["hidden_dims"]
    raw = checkpoint["categories"] if version == FORMAT_VERSION else None
    categories = CategoryEncoder(**raw) if raw is not None else None
    with torch.random.fork_rng(devices=[]):
        model = OrdinalModel(
            checkpoint["n_features"],
            checkpoint["n_classes"],
            encoder=encoder,
            head=checkpoint["head"],
            head_options=checkpoint["head_options"],
            # A format-2 file written elsewhere may predate the dtype key;
            # v0.1.0 always built float32 parameters, so that is the fallback.
            dtype=_dtype_from_name(checkpoint.get("dtype", "torch.float32")),
            **options,
        )
    if encoder is not None and model._custom_layout != custom_layout:
        raise ValueError("The supplied encoder's architecture differs from the saved one.")
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    state = checkpoint.get("posterior") if version == FORMAT_VERSION else None
    posterior = HeadPosterior(**state) if state is not None else None
    return Predictor(model, tuple(checkpoint["classes"]), categories, posterior)
