"""Prediction checkpoints: network, head, scaling, and category order together.

Format 2 records the head name and options alongside the feature architecture.
Format 1 files are migrated explicitly: v0.1.0 stored one `score_net` Sequential
whose final Linear is now the proportional-odds head's score layer, so the keys
are remapped rather than merely relabeled with a new version number.
"""

from __future__ import annotations

import os
from pathlib import Path

import torch

from .data import class_order
from .model import OrdinalModel
from .predict import Predictor

FORMAT_VERSION = 2


def _dtype_from_name(name):
    """Resolve a stored dtype name, so a float64 model does not reload as float32."""
    dtype = getattr(torch, name.removeprefix("torch."), None)
    if not isinstance(dtype, torch.dtype) or not dtype.is_floating_point:
        raise ValueError(f"Unsupported checkpoint dtype {name!r}.")
    return dtype


def save(predictor: Predictor, path: str | os.PathLike[str]) -> None:
    """Write a prediction checkpoint; optimizer state is intentionally not included.

    The file holds the architecture, head, weights, parameter dtype, feature
    scaling and category order, so `load` can rebuild a working `Predictor`.
    Parent directories are created as needed.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    model = predictor.model
    torch.save(
        {
            "format_version": FORMAT_VERSION,
            "n_features": model.n_features,
            "n_classes": model.n_classes,
            "hidden_dims": list(model.hidden_dims),
            "head": model.head_name,
            "head_options": dict(model.head_options),
            "dtype": str(model.parameter_dtype),
            # Plain Python labels only: weights_only loading rejects NumPy scalars.
            "classes": list(class_order(predictor.classes)),
            "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        },
        path,
    )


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
        "format_version": FORMAT_VERSION,
        "head": "proportional_odds",
        "head_options": {},
        "dtype": "torch.float32",  # v0.1.0 always built float32 parameters
        "state_dict": state,
    }


def load(path: str | os.PathLike[str]) -> Predictor:
    """Restore a `Predictor` on CPU from a checkpoint written by `save`.

    Reads current (format 2) and v0.1.0 (format 1) checkpoints. Loading uses
    ``torch.load(weights_only=True)``, so no arbitrary code is executed.
    """
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    version = checkpoint["format_version"]
    if version == 1:
        checkpoint = _migrate_v1(checkpoint)
    elif version != FORMAT_VERSION:
        raise ValueError(f"Unsupported checkpoint format {version!r}.")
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
        )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return Predictor(model, tuple(checkpoint["classes"]))
