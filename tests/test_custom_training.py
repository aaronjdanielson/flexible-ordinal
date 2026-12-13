"""Custom PyTorch encoders use the same trainer, selection and prediction APIs."""

from copy import deepcopy

import numpy as np
import pytest
import torch
from torch import nn

from flexible_ordinal import OrdinalClassifier, fit, select_head


def test_estimator_trains_a_private_copy_and_preserves_batchnorm_and_sampling():
    X = np.random.default_rng(42).normal(size=(21, 2))
    classes = ["low", "medium", "high"]
    y = np.asarray(classes)[np.arange(len(X)) % 3]
    template = nn.Sequential(nn.Linear(2, 5), nn.BatchNorm1d(5), nn.Tanh())
    before = deepcopy(template.state_dict())
    estimator = OrdinalClassifier(
        encoder=template,
        classes=classes,
        head="continuation",
        weight_decay=0,
        batch_size=8,
        epochs=3,
    ).fit(X[:17], y[:17], sample_weight=np.arange(1, 18), X_val=X[17:], y_val=y[17:])

    trained = estimator.encoder_
    assert trained is estimator.predictor_.model.feature_net
    assert trained is not template and not trained.training and template.training
    assert not torch.equal(trained[0].weight, before["0.weight"])
    # The last singleton joins the second batch. Shape inference must not update statistics.
    assert trained[1].num_batches_tracked.item() == 2 * estimator.best_epoch_
    for key, value in template.state_dict().items():
        assert torch.equal(value, before[key])
    assert all(p.grad is None for p in template.parameters())

    draws = estimator.sample(X[17:], n_draws=12, seed=7)
    assert draws.shape == (4, 12) and np.isin(draws, classes).all()
    np.testing.assert_array_equal(draws, estimator.predictor_.sample(X[17:], n_draws=12, seed=7))


@pytest.mark.parametrize("use_factory", [False, True])
def test_heads_get_independent_encoders_and_reproduce_single_fits(use_factory):
    X = [[i / 10, "north" if i % 2 else "south"] for i in range(24)]
    y = np.arange(len(X)) % 3
    splits = X[:18], y[:18], X[18:], y[18:]

    def build(width):
        assert width == 5  # one numeric input and a four-dimensional embedding
        return nn.Sequential(nn.Linear(width, 7), nn.SiLU(), nn.Dropout(0.2))

    options = dict(
        classes=[0, 1, 2],
        encoder=build if use_factory else build(5),
        categorical_features={1: 4},
        feature_gates=[1],
        seed=9,
        epochs=3,
    )
    heads = ["adjacent", "continuation"]
    with torch.random.fork_rng(devices=[]):
        before = torch.random.get_rng_state()
        selection = select_head(*splits, heads=heads, **options)
        assert torch.equal(torch.random.get_rng_state(), before)
        torch.rand(5)
        alone = fit(*splits, head=heads[1], **options)
    first, second = (selection.results[h] for h in heads)
    a, b = (result.predictor.model.feature_net for result in (first, second))
    assert a[0].weight.data_ptr() != b[0].weight.data_ptr()
    assert second.history == alone.history
    np.testing.assert_array_equal(
        second.predictor.predict_proba(X), alone.predictor.predict_proba(X)
    )


def test_sklearn_clone_preserves_the_encoder_template():
    clone = pytest.importorskip("sklearn.base").clone
    template = nn.Linear(2, 4)
    estimator = OrdinalClassifier().set_params(encoder=template)
    copied = clone(estimator).get_params()["encoder"]
    assert copied is not template
    assert torch.equal(copied.weight, template.weight)


def test_frozen_template_layers_stay_fixed_while_the_rest_trains():
    rng = np.random.default_rng(3)
    X, y = rng.normal(size=(60, 3)), np.arange(60) % 3
    template = nn.Sequential(nn.Linear(3, 8), nn.Tanh(), nn.Linear(8, 4))
    template[0].requires_grad_(False)
    before = deepcopy(template.state_dict())
    trained = OrdinalClassifier(encoder=template, epochs=3, weight_decay=1e-2).fit(X, y).encoder_
    assert not trained[0].weight.requires_grad
    torch.testing.assert_close(trained[0].weight, before["0.weight"], rtol=0, atol=0)
    torch.testing.assert_close(trained[0].bias, before["0.bias"], rtol=0, atol=0)
    assert not torch.equal(trained[2].weight, before["2.weight"])
