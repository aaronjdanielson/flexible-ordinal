"""Conditional Gaussian posterior for the selected head, in raw parameter coordinates."""

from __future__ import annotations

import math
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from numbers import Real
from typing import cast

import numpy as np
import torch
from torch import Tensor, nn
from torch.func import functional_call

from .heads import SConcaveHead, _concave_weights, assert_normalized
from .mlp import checked_integer


@dataclass(frozen=True)
class LaplaceConfig:
    """Settings for a full-covariance Laplace approximation on the head.

    Independent zero-mean Gaussian priors have standard deviation ``prior_scale``
    on every raw head parameter, including biases, unconstrained cutpoint gaps
    and the raw s-concave shape. ``max_iter`` bounds the total optimizer iterations.
    ``max_parameters`` guards against an unexpectedly large dense Hessian.
    """

    prior_scale: float = 1.0
    max_iter: int = 250
    max_parameters: int = 2048

    def __post_init__(self) -> None:
        _check_scale(self.prior_scale)
        checked_integer(self.max_iter, "max_iter")
        checked_integer(self.max_parameters, "max_parameters")


def _check_scale(scale: float) -> None:
    if not isinstance(scale, Real) or isinstance(scale, bool) or not 0 < scale < math.inf:
        raise ValueError("prior_scale must be positive and finite.")


def resolve_laplace(laplace: bool | LaplaceConfig) -> LaplaceConfig | None:
    if isinstance(laplace, LaplaceConfig):
        return laplace
    if isinstance(laplace, bool):
        return LaplaceConfig() if laplace else None
    raise TypeError("laplace must be True, False or a LaplaceConfig.")


# eq=False: generated equality would compare tensors elementwise and raise.
@dataclass(frozen=True, eq=False)
class HeadPosterior:
    """Laplace approximation conditional on the encoder and the selected head.

    Attributes
    ----------
    head_name : str
        Name of the head the posterior belongs to.
    mode : Tensor
        MAP vector of the raw head parameters, in `named_parameters()` order.
    precision_cholesky : Tensor
        Lower triangle L with L @ L.T equal to the posterior precision, the
        Hessian of the negative log posterior at `mode`.
    prior_scale : float
        Standard deviation of the Gaussian prior on each raw parameter.
    n_observations : int
        Training rows with positive weight, the rows in the likelihood.
    n_iter : int
        Optimizer iterations, including any Newton corrections.
    gradient_norm : float
        Largest absolute component of the negative log posterior gradient at
        `mode`.

    Both tensors are float64 on the CPU.
    """

    head_name: str
    mode: Tensor
    precision_cholesky: Tensor
    prior_scale: float
    n_observations: int
    n_iter: int
    gradient_norm: float

    def __post_init__(self) -> None:
        _check_scale(self.prior_scale)
        checked_integer(self.n_observations, "n_observations")
        checked_integer(self.n_iter, "n_iter", minimum=0)
        if not 0 <= self.gradient_norm < math.inf:
            raise ValueError("Invalid posterior gradient norm.")
        factor = self.precision_cholesky
        p = self.mode.numel()
        if (
            self.mode.shape != (p,)
            or p == 0
            or factor.shape != (p, p)
            or any(t.dtype != torch.float64 or t.device.type != "cpu" for t in (self.mode, factor))
            or not torch.isfinite(self.mode).all()
            or not torch.isfinite(factor).all()
            or not (factor.diagonal() > 0).all()
            or not torch.equal(factor, factor.tril())
        ):
            raise ValueError("Invalid posterior mode or precision Cholesky factor.")

    def check_head(self, head: nn.Module) -> None:
        if self.head_name != head.name or self.mode.numel() != sum(
            p.numel() for p in head.parameters()
        ):
            raise ValueError("The posterior does not match the fitted head.")

    def sample_parameters(self, n_draws: int = 1000, seed: int | None = None) -> Tensor:
        """Draw a (draws, parameters) matrix without forming a covariance inverse."""
        n_draws = checked_integer(n_draws, "n_draws")
        # Stream zero is always for parameters. Stream one is reserved for labels.
        rng = np.random.default_rng(np.random.SeedSequence(seed, spawn_key=(0,)))
        z = torch.from_numpy(rng.standard_normal((n_draws, len(self.mode))))
        delta = torch.linalg.solve_triangular(self.precision_cholesky.T, z.T, upper=True)
        return self.mode + delta.T


class _PackedHead:
    """Evaluate one raw parameter vector without writing into the fitted network."""

    def __init__(self, head: nn.Module):
        self.head = deepcopy(head).cpu().double().eval()
        self.shapes = {name: p.shape for name, p in self.head.named_parameters()}
        self.sizes = [shape.numel() for shape in self.shapes.values()]

    def unpack(self, theta: Tensor) -> dict[str, Tensor]:
        return {
            name: part.view(shape)
            for (name, shape), part in zip(
                self.shapes.items(), theta.split(self.sizes), strict=True
            )
        }

    def __call__(self, theta: Tensor, x: Tensor) -> Tensor:
        return functional_call(self.head, self.unpack(theta), (x,), strict=True)

    def probabilities(self, parameters: Tensor, x: Tensor) -> Tensor:
        """Evaluate a block of draws. Move scalar validation outside vmap."""

        def log_probs(t: Tensor) -> Tensor:
            return functional_call(
                self.head, self.unpack(t), (x,), {"validate": False}, strict=True
            )

        log_p = torch.vmap(log_probs, out_dims=1)(parameters)
        if not torch.isfinite(log_p).all():
            raise FloatingPointError("Nonfinite probabilities under a posterior draw.")
        assert_normalized(log_p.flatten(0, 1))
        return log_p.exp()


def fit_head(
    head: nn.Module, x: Tensor, y: Tensor, weights: Tensor | None, config: LaplaceConfig
) -> HeadPosterior:
    """Fit a new conditional MAP, then differentiate the summed negative log posterior."""
    p = sum(t.numel() for t in head.parameters())
    if p > config.max_parameters:
        raise ValueError(
            f"Laplace needs a dense {p} x {p} Hessian. Reduce the encoder output width "
            f"or increase LaplaceConfig(max_parameters={config.max_parameters})."
        )
    packed = _PackedHead(head)
    theta = nn.Parameter(nn.utils.parameters_to_vector(packed.head.parameters()).detach().clone())
    scale = float(config.prior_scale)
    w = torch.ones(len(y), dtype=torch.float64) if weights is None else weights.double()
    # Zero-weight rows count as absent, as in the point fit: they add no
    # likelihood or curvature, and the mean-one scaling covers the rest only.
    active = w > 0
    x, y, w = x[active], y[active], w[active]
    w = w / w.mean()

    def objective(t: Tensor) -> Tensor:
        logp = packed(t, x).gather(1, y[:, None]).flatten()
        return -w.dot(logp) + 0.5 * (t / scale).square().sum()

    optimizer = torch.optim.LBFGS(
        [theta],
        max_iter=int(config.max_iter),
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-8,
        tolerance_change=1e-14,
    )

    def closure() -> Tensor:
        optimizer.zero_grad(set_to_none=True)
        loss = objective(theta)
        if not torch.isfinite(loss):
            raise FloatingPointError(
                "Nonfinite Laplace objective. Check the features and prior_scale."
            )
        loss.backward()
        return loss

    optimizer.step(closure)
    iterations = int(optimizer.state[theta]["n_iter"])
    mode = theta.detach()
    # L-BFGS is used for optimization only. Its inverse approximation is not
    # the curvature of the posterior, particularly along weakly identified axes.
    work_size = len(y) * cast(int, packed.head.n_classes)
    grad = torch.autograd.functional.jacobian(objective, mode)
    norm = float(grad.abs().max())
    # A summed likelihood can be too large to resolve another decrease in
    # float64 even when its gradient is still measurable. Try up to three
    # Newton corrections, within the iteration limit, and recompute curvature.
    for correction in range(4):
        if isinstance(packed.head, SConcaveHead):
            _check_smooth(packed, mode, x)
        if not math.isfinite(norm) or (
            norm > 1e-5 and (iterations >= config.max_iter or correction == 3)
        ):
            raise RuntimeError(
                f"Laplace MAP did not converge (max absolute gradient {norm:.3g}). "
                "Increase max_iter, reduce prior_scale or use a better-conditioned head."
            )
        precision = _hessian(objective, mode, work_size)
        factor, info = torch.linalg.cholesky_ex(precision)
        if info.item() or not torch.isfinite(factor).all():
            raise RuntimeError(
                "Laplace precision is not positive definite. Try a smaller prior_scale "
                "or a different head. No covariance correction was applied."
            )
        if norm <= 1e-5:
            return HeadPosterior(str(head.name), mode, factor, scale, len(y), iterations, norm)
        proposal = mode - torch.cholesky_solve(grad[:, None], factor).flatten()
        new_grad = torch.autograd.functional.jacobian(objective, proposal)
        new_norm = float(new_grad.abs().max())
        current = float(objective(mode))
        if new_norm >= norm or float(objective(proposal)) > current + 1e-12 * (1 + abs(current)):
            break
        mode, grad, norm = proposal, new_grad, new_norm
        iterations += 1
    raise RuntimeError(
        f"Laplace MAP refinement stalled (max absolute gradient {norm:.3g}). "
        "Try a smaller prior_scale or a different head."
    )


def _check_smooth(packed: _PackedHead, mode: Tensor, x: Tensor) -> None:
    # Subtracting max(w) inside the s-deformation makes modal ties nonsmooth.
    params = packed.unpack(mode)
    out = nn.functional.linear(x, params["transform.weight"], params["transform.bias"])
    top = _concave_weights(out[:, 0], out[:, 1:]).topk(2, dim=1).values
    if ((top[:, 0] - top[:, 1]) < 1e-8).any():
        raise RuntimeError(
            "Laplace curvature is unreliable at an s_concave modal tie. "
            "Try the smooth log_concave head or retain the point fit."
        )


def _hessian(objective: Callable[[Tensor], Tensor], mode: Tensor, work_size: int) -> Tensor:
    """Exact autograd Hessian. Bound the number of simultaneous reverse sweeps."""
    t = mode.detach().requires_grad_()
    (grad,) = torch.autograd.grad(objective(t), t, create_graph=True)
    n = len(t)
    block = max(1, min(64, 1_000_000 // max(work_size, n)))
    result = t.new_empty(n, n)
    for first in range(0, n, block):
        stop = min(n, first + block)
        basis = t.new_zeros(stop - first, n)
        basis[:, first:stop].fill_diagonal_(1)
        (rows,) = torch.autograd.grad(
            grad, t, grad_outputs=basis, is_grads_batched=True, retain_graph=stop < n
        )
        result[first:stop] = rows
    return (result + result.T) * 0.5
