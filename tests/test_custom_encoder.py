"""The custom encoder boundary and the weights-only checkpoint contract."""

import numpy as np
import pytest
import torch
from torch import nn

from flexible_ordinal import HEADS, OrdinalModel, Predictor, fit, load, save


class SplitGate(nn.Module):
    """Locally defined architecture whose forward is supplied by the user."""

    def __init__(self, width):
        super().__init__()
        self.project = nn.Linear(width, 12)
        self.norm = nn.BatchNorm1d(6)

    def forward(self, x):
        a, b = self.project(x).chunk(2, dim=1)
        return self.norm(a * b.sigmoid())


# Older PyTorch releases warn that lazy modules are experimental.
@pytest.mark.filterwarnings("ignore:Lazy modules are a new feature")
@pytest.mark.parametrize("head", list(HEADS))
def test_custom_encoder_with_lazy_width_and_each_head(head):
    template = nn.Sequential(nn.LazyLinear(8), nn.GLU())
    model = OrdinalModel(3, 4, encoder=template, head=head, dtype=torch.float64)
    x = torch.randn(6, 3)
    log_p = model(x)
    assert log_p.shape == (6, 4)
    torch.testing.assert_close(log_p.exp().sum(1), torch.ones(6, dtype=torch.float64))
    assert model.output_width == 4
    assert model.feature_net[0].in_features == 3
    assert template[0].has_uninitialized_params()
    (-log_p[:, 0].mean()).backward()
    grad = model.feature_net[0].weight.grad
    assert torch.isfinite(grad).all() and grad.abs().sum() > 0


def test_custom_checkpoint_preserves_raw_categories_and_predictions(tmp_path):
    data = [[i / 10, "a" if i % 2 else "b"] for i in range(24)]
    valid = [[1.0, "a"], [2.0, "new"]]
    fitted = fit(
        data,
        np.arange(24) % 3,
        valid,
        [1, 2],
        classes=[0, 1, 2],
        categorical_features={1: 4},
        feature_gates=True,
        encoder=SplitGate,
        epochs=3,
        head="continuation",
    ).predictor
    path = tmp_path / "custom.pt"
    save(fitted, path)
    checkpoint = torch.load(path, weights_only=True)
    assert checkpoint["format_version"] == 3 and checkpoint["custom_layout"]
    with pytest.raises(ValueError, match="encoder="):
        load(path)
    template = SplitGate(5)
    for supplied in (SplitGate, template):
        rng = torch.random.get_rng_state()
        restored = load(path, encoder=supplied)
        assert torch.equal(rng, torch.random.get_rng_state())
        assert not restored.model.feature_net.training
        assert restored.model.feature_net is not supplied
        np.testing.assert_array_equal(restored.predict_proba(valid), fitted.predict_proba(valid))
        np.testing.assert_array_equal(
            restored.sample(valid, n_draws=30, seed=8), fitted.sample(valid, n_draws=30, seed=8)
        )
    assert template.norm.num_batches_tracked.item() == 0


def test_checkpoint_rejects_same_width_different_module_and_late_replacement(tmp_path):
    model = OrdinalModel(2, 3, encoder=nn.Sequential(nn.Linear(2, 5), nn.ReLU()))
    path = tmp_path / "custom.pt"
    predictor = Predictor(model, (1, 2, 3))
    save(predictor, path)
    with pytest.raises(ValueError, match="architecture differs"):
        load(path, encoder=nn.Sequential(nn.Linear(2, 5), nn.SiLU()))
    model.feature_net[1] = nn.SiLU()
    with pytest.raises(ValueError, match="different network"):
        save(predictor, path)
    assert isinstance(
        load(path, encoder=nn.Sequential(nn.Linear(2, 5), nn.ReLU())).model.feature_net[1], nn.ReLU
    )


def test_builtin_checkpoint_rejects_external_encoder(tmp_path):
    path = tmp_path / "built-in.pt"
    save(Predictor(OrdinalModel(2, 3), (1, 2, 3)), path)
    with pytest.raises(ValueError, match="built-in MLP"):
        load(path, encoder=nn.Identity())


@pytest.mark.parametrize(
    "option",
    [
        {"activation": "relu"},
        {"dropout": 0.2},
        {"normalization": "batchnorm"},
        {"residual": True},
        {"hidden_dims": (5,)},
        {"n_layers": 2},
    ],
)
def test_custom_module_conflicts_with_mlp_settings(option):
    with pytest.raises(ValueError, match="encoder replaces"):
        OrdinalModel(2, 3, encoder=nn.Identity(), **option)


@pytest.mark.parametrize(
    "encoder, error, message",
    [
        (3, TypeError, "torch.nn.Module"),
        (lambda width: None, TypeError, "factory"),
        (nn.Linear(5, 2), ValueError, "input width"),
        (nn.Flatten(0), ValueError, "floating tensor"),
        (nn.GRU(2, 4), ValueError, "floating tensor"),
    ],
)
def test_invalid_custom_encoders(encoder, error, message):
    with pytest.raises(error, match=message):
        OrdinalModel(2, 3, encoder=encoder)


def test_recheck_shape_during_training():
    class RemovesRows(nn.Module):
        def forward(self, x):
            return x[:-1] if self.training else x

    model = OrdinalModel(2, 3, encoder=RemovesRows())
    with pytest.raises(ValueError, match="floating tensor"):
        model(torch.ones(6, 2))
