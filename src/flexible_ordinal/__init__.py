"""Nonlinear ordered-logistic regression with a deliberately small public API."""

from .evaluate import evaluate
from .heads import HEADS
from .io import load, save
from .losses import LOSSES
from .model import OrdinalModel
from .predict import Predictor
from .train import FitResult, fit

__all__ = [
    "OrdinalModel", "Predictor", "FitResult", "fit", "evaluate", "save", "load",
    "HEADS", "LOSSES",
]
