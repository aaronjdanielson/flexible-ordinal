"""The optimizer and optimizer_options arguments of fit and OrdinalClassifier."""

import math

import numpy as np
import pytest
import torch

from flexible_ordinal import OPTIMIZERS, OrdinalClassifier, fit

CLASSES = ("low", "mid", "high")
SMALL = {"classes": CLASSES, "hidden_dims": (8,), "epochs": 15, "patience": 15}


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(5)
    X = rng.normal(size=(300, 3))
    latent = X[:, 0] - 0.5 * X[:, 1] + rng.logistic(size=300)
    y = np.asarray(CLASSES)[np.digitize(latent, [-0.7, 0.7])]
    return X[:200], y[:200], X[200:], y[200:]


def _state(result):
    return result.predictor.model.state_dict()


def _same_fit(first, second):
    pairs = zip(_state(first).values(), _state(second).values(), strict=True)
    return all(torch.equal(a, b) for a, b in pairs)


def test_default_is_adam_by_name_and_by_class(data):
    default = fit(*data, **SMALL)
    assert _same_fit(default, fit(*data, optimizer="adam", **SMALL))
    assert _same_fit(default, fit(*data, optimizer=torch.optim.Adam, **SMALL))


def test_optimizers_registry_is_read_only():
    assert set(OPTIMIZERS) == {"adam", "adamw", "sgd", "rmsprop"}
    with pytest.raises(TypeError):
        OPTIMIZERS["lbfgs"] = torch.optim.LBFGS  # type: ignore[index]


@pytest.mark.parametrize("name", sorted(OPTIMIZERS))
def test_every_named_optimizer_trains(data, name):
    result = fit(*data, optimizer=name, learning_rate=0.05, **SMALL)
    best = result.history[result.best_epoch - 1]["valid_nll"]
    assert best < math.log(len(CLASSES))  # better than predicting uniformly


def test_any_optimizer_class_or_factory(data):
    nadam = fit(*data, optimizer=torch.optim.NAdam, **SMALL)
    assert not _same_fit(nadam, fit(*data, **SMALL))

    def heavy_ball(param_groups, lr):
        return torch.optim.SGD(param_groups, lr=lr, momentum=0.9)

    factory = fit(*data, optimizer=heavy_ball, learning_rate=0.05, **SMALL)
    options = fit(
        *data, optimizer="sgd", optimizer_options={"momentum": 0.9}, learning_rate=0.05, **SMALL
    )
    assert _same_fit(factory, options)


def test_optimizer_options_reach_the_optimizer(data):
    plain = fit(*data, optimizer="sgd", learning_rate=0.05, **SMALL)
    momentum = fit(
        *data, optimizer="sgd", optimizer_options={"momentum": 0.9}, learning_rate=0.05, **SMALL
    )
    assert not _same_fit(plain, momentum)
    betas = fit(*data, optimizer_options={"betas": (0.5, 0.9)}, **SMALL)
    assert not _same_fit(betas, fit(*data, **SMALL))


def test_optimizer_without_weight_decay_needs_zero_decay(data):
    with pytest.raises(ValueError, match="Rprop has no weight_decay option"):
        fit(*data, optimizer=torch.optim.Rprop, **SMALL)
    fit(*data, optimizer=torch.optim.Rprop, weight_decay=0.0, **SMALL)


@pytest.mark.parametrize(
    ("optimizer", "options", "error", "message"),
    [
        ("adagrad", None, ValueError, r"Unknown optimizer 'adagrad'; use one of \['adam'"),
        ("Adam", None, ValueError, "Unknown optimizer 'Adam'"),
        (torch.optim.LBFGS, None, ValueError, "LBFGS is not supported"),
        (3, None, TypeError, "optimizer must be a name from OPTIMIZERS"),
        (lambda groups, lr: "sgd", None, TypeError, "returned str, not a torch.optim.Optimizer"),
        ("adam", {"lr": 0.1}, ValueError, r"may not contain \['lr'\]"),
        ("adam", {"weight_decay": 0.1}, ValueError, r"may not contain \['weight_decay'\]"),
        ("adam", {"params": []}, ValueError, r"may not contain \['params'\]"),
        ("sgd", {"momentum_": 0.9}, ValueError, "Invalid optimizer_options for SGD"),
        ("sgd", {"momentum": -1.0}, ValueError, "momentum"),
    ],
)
def test_invalid_optimizer_settings(data, optimizer, options, error, message):
    with pytest.raises(error, match=message):
        fit(*data, optimizer=optimizer, optimizer_options=options, **SMALL)


def test_estimator_passes_optimizer_settings_through(data):
    X, y = data[0], data[1]
    settings = {"classes": CLASSES, "hidden_dims": (8,), "epochs": 15, "patience": 15}
    adam = OrdinalClassifier(**settings).fit(X, y)
    sgd = OrdinalClassifier(
        optimizer="sgd", optimizer_options={"momentum": 0.9}, learning_rate=0.05, **settings
    ).fit(X, y)
    assert not np.array_equal(adam.predict_proba(X), sgd.predict_proba(X))
    with pytest.raises(ValueError, match="Unknown optimizer"):
        OrdinalClassifier(optimizer="adagrad", **settings).fit(X, y)


def test_estimator_with_optimizer_class_clones_and_shows_in_repr():
    sklearn_base = pytest.importorskip("sklearn.base")
    options = {"decoupled_weight_decay": True}
    model = OrdinalClassifier(optimizer=torch.optim.NAdam, optimizer_options=options)
    copy = sklearn_base.clone(model)
    assert copy.optimizer is torch.optim.NAdam
    assert copy.optimizer_options == {"decoupled_weight_decay": True}
    assert "optimizer=<class 'torch.optim.nadam.NAdam'>" in repr(model)
