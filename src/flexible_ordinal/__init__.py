"""Neural ordinal regression with interchangeable probability heads and losses.

Eight heads (proportional odds, flexible cumulative, continuation ratio,
adjacent category, log-concave, s-concave, interlacing, and an unordered
softmax control) share one feature network, training loop, prediction interface, and set of
proper scoring rules. `OrdinalClassifier` wraps them in a scikit-learn-style
estimator; `fit` and `select_head` are the lower-level functions underneath.
"""

from .estimator import OrdinalClassifier, ordinal_scorer
from .evaluate import calibration, evaluate, score_predictions
from .heads import HEADS
from .io import load, save
from .laplace import HeadPosterior, LaplaceConfig
from .losses import LOSSES
from .model import OrdinalModel
from .predict import Predictor
from .selection import HeadSelection, select_head
from .train import OPTIMIZERS, FitResult, fit

__version__ = "0.3.1"

__all__ = [
    "HEADS",
    "LOSSES",
    "OPTIMIZERS",
    "FitResult",
    "HeadPosterior",
    "HeadSelection",
    "LaplaceConfig",
    "OrdinalClassifier",
    "OrdinalModel",
    "Predictor",
    "__version__",
    "calibration",
    "evaluate",
    "fit",
    "load",
    "ordinal_scorer",
    "save",
    "score_predictions",
    "select_head",
]
