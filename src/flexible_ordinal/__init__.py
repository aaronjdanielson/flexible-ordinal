"""Neural ordinal regression with interchangeable probability heads and losses.

Seven heads (proportional odds, flexible cumulative, continuation ratio,
adjacent category, log-concave, s-concave, and an unordered softmax control) share one feature
network, training loop, prediction interface, and set of proper scoring rules.
"""

from .evaluate import calibration, evaluate, score_predictions
from .heads import HEADS
from .io import load, save
from .losses import LOSSES
from .model import OrdinalModel
from .predict import Predictor
from .train import FitResult, fit

__version__ = "0.2.0"

__all__ = [
    "HEADS",
    "LOSSES",
    "FitResult",
    "OrdinalModel",
    "Predictor",
    "__version__",
    "calibration",
    "evaluate",
    "fit",
    "load",
    "save",
    "score_predictions",
]
