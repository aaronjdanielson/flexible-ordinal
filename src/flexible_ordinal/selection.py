"""Choose a probability head by validation NLL."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from numpy.typing import ArrayLike

from .data import Label
from .heads import HEADS
from .laplace import LaplaceConfig, resolve_laplace
from .predict import Predictor
from .train import DEFAULT_BATCH_SIZE, FitResult, fit


@dataclass
class HeadSelection:
    """What `select_head` returns: every candidate fit and the one selected.

    Attributes
    ----------
    best : FitResult
        The fit with the lowest validation NLL.
    scores : dict of str to float
        Each candidate head's validation NLL at its selected epoch, in the order
        the heads were fitted. Lower is better.
    results : dict of str to FitResult
        Every candidate fit, keyed by head.
    """

    best: FitResult
    scores: dict[str, float]
    results: dict[str, FitResult]

    @property
    def head(self) -> str:
        """The name of the selected head."""
        return self.best.head

    @property
    def predictor(self) -> Predictor:
        """The selected fit's predictor."""
        return self.best.predictor


def select_head(
    X_train: ArrayLike,
    y_train: ArrayLike,
    X_valid: ArrayLike,
    y_valid: ArrayLike,
    *,
    classes: Sequence[Label],
    heads: Sequence[str] | None = None,
    laplace: bool | LaplaceConfig = False,
    **fit_options: Any,
) -> HeadSelection:
    """Fit several heads on the same rows and keep the one with the lowest validation NLL.

    Every candidate is fitted by `fit` with the same split, seed, and options, so
    the comparison isolates the probability model. The validation rows both stop
    each fit and choose between them, which makes the winning score slightly
    optimistic; score the selected model on separate test rows.

    Parameters
    ----------
    X_train, y_train, X_valid, y_valid, classes
        As for `fit`.
    heads : sequence of str, optional
        Candidate heads, by name. The default is every head in `HEADS`,
        including the unordered softmax control. Ties go to the earlier head.
    laplace : bool or LaplaceConfig, default False
        Fit a Laplace posterior only for the winner, using the training rows
        and its frozen encoder. Validation NLL uses the point estimates.
    **fit_options
        Any other keyword argument of `fit` (`loss`, `hidden_dims`, `epochs`,
        `seed`, `sample_weight`, ...), applied to every candidate.

    Returns
    -------
    HeadSelection
        The selected fit, every candidate's validation NLL, and every fit.
    """
    if isinstance(heads, str):
        raise TypeError("heads must be a sequence of head names, not a single string.")
    candidates = tuple(HEADS) if heads is None else tuple(heads)
    if not candidates:
        raise ValueError("heads must name at least one head.")
    unknown = [name for name in candidates if name not in HEADS]
    if unknown:
        raise ValueError(f"Unknown heads {unknown!r}; choose from {sorted(HEADS)}.")
    if len(set(candidates)) != len(candidates):
        raise ValueError("heads must not repeat a name.")
    if "head" in fit_options:
        raise TypeError("Pass candidate heads as heads=, not head=.")

    config = resolve_laplace(laplace)
    results = {
        name: fit(X_train, y_train, X_valid, y_valid, classes=classes, head=name, **fit_options)
        for name in candidates
    }
    scores = {
        name: result.history[result.best_epoch - 1]["valid_nll"] for name, result in results.items()
    }
    best = min(scores, key=scores.__getitem__)
    if config is not None:
        results[best].predictor.fit_laplace(
            X_train,
            y_train,
            sample_weight=fit_options.get("sample_weight"),
            config=config,
            batch_size=fit_options.get("batch_size", DEFAULT_BATCH_SIZE),
        )
    return HeadSelection(results[best], scores, results)
