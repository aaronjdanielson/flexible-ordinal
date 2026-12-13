"""Build a fresh feature module for each fit and check the ordinal head interface."""

from __future__ import annotations

from collections.abc import Callable
from copy import deepcopy

import torch
from torch import nn

Encoder = nn.Module | Callable[[int], nn.Module]


def check_output(value: object, rows: int, width: int | None = None) -> torch.Tensor:
    """Require one fixed-width floating feature vector per input row."""
    if (
        not isinstance(value, torch.Tensor)
        or not value.is_floating_point()
        or value.ndim != 2
        or value.shape[0] != rows
        or value.shape[1] == 0
        or (width is not None and value.shape[1] != width)
    ):
        observed = (
            f"{tuple(value.shape)} with dtype {value.dtype}"
            if isinstance(value, torch.Tensor)
            else type(value).__name__
        )
        raise ValueError(
            f"encoder must return a floating tensor of shape ({rows}, "
            f"{width or 'output_width'}) with a positive, fixed width. Got {observed}."
        )
    return value


def make_encoder(
    encoder: Encoder, input_width: int, dtype: torch.dtype | None
) -> tuple[nn.Module, int]:
    """Preserve pretrained weights and infer output width without updating BatchNorm."""
    if isinstance(encoder, nn.Module):
        try:
            module = deepcopy(encoder)
        except Exception as exc:
            raise TypeError(
                "Could not copy encoder. Pass a factory that takes the input width "
                "and returns a fresh torch.nn.Module."
            ) from exc
    elif callable(encoder):
        module = encoder(input_width)
    else:
        raise TypeError("encoder must be a torch.nn.Module or a factory taking the input width.")
    if not isinstance(module, nn.Module):
        raise TypeError("The encoder factory must return a torch.nn.Module.")

    dtype = dtype or torch.get_default_dtype()
    module.to(device="cpu", dtype=dtype)
    module.eval()
    # A real forward pass also materializes lazy parameters before optimizer setup.
    try:
        with torch.no_grad():
            probe = module(torch.zeros(2, input_width, device="cpu", dtype=dtype))
    except Exception as exc:
        raise ValueError(
            f"encoder could not process a batch of shape (2, {input_width}) after input "
            f"preprocessing. Check its input width and forward method. {exc}"
        ) from exc
    module.train()
    return module, check_output(probe, 2).shape[1]


def module_layout(module: nn.Module) -> list[tuple[str, str, str, list[tuple[str, tuple]]]]:
    """Describe registered layers and settings using only weights-only-safe metadata.

    Class names and extra_repr catch changes invisible to a state dict, such
    as replacing SiLU with ReLU or changing a LeakyReLU slope. This cannot
    verify the Python code inside a user-defined forward method.
    """
    rows = []
    for name, child in module.named_modules():
        own = [*child.named_parameters(recurse=False), *child.named_buffers(recurse=False)]
        shapes = sorted((key, tuple(value.shape)) for key, value in own)
        cls = type(child)
        rows.append((name, f"{cls.__module__}.{cls.__qualname__}", child.extra_repr(), shapes))
    return rows
