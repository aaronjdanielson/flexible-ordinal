"""The tabular input layout, shared encoder and each probability head."""

import numpy as np
import pytest
import torch
from torch import nn

from flexible_ordinal import HEADS, OrdinalModel
from flexible_ordinal.heads import make_head


def test_default_network_preserves_original_parameter_order_and_rng():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(9)
        net = nn.Sequential(nn.Linear(3, 32), nn.SiLU(), nn.Linear(32, 32), nn.SiLU())
        head = make_head("proportional_odds", 32, 4)
        expected_state = torch.get_rng_state()
        torch.manual_seed(9)
        model = OrdinalModel(3, 4)
        assert torch.equal(torch.get_rng_state(), expected_state)
    x = torch.arange(9).float().view(3, 3)
    assert torch.equal(model(x), head(net(x)))
    expected = {f"feature_net.{key}" for key in net.state_dict()}
    expected.update(f"head.{key}" for key in head.state_dict())
    assert set(model.state_dict()) == expected | {"feature_mean", "feature_scale"}


@pytest.mark.parametrize(
    "options, widths",
    [
        ({"n_layers": 3}, (32, 32, 32)),
        ({"hidden_dims": 8}, (8,)),
        ({"hidden_dims": np.int64(5), "n_layers": np.int64(2)}, (5, 5)),
        ({"hidden_dims": np.array([6, 4, 3]), "n_layers": 3}, (6, 4, 3)),
        ({"hidden_dims": ()}, ()),
        ({"n_layers": 0}, ()),
    ],
)
def test_hidden_widths(options, widths):
    model = OrdinalModel(3, 4, **options)
    assert model.hidden_dims == widths
    assert all(type(width) is int for width in model.hidden_dims)
    assert model.shared_features(torch.randn(3, 3)).shape == (3, widths[-1] if widths else 3)


@pytest.mark.parametrize(
    "activation, cls",
    [
        ("silu", nn.SiLU),
        ("relu", nn.ReLU),
        ("gelu", nn.GELU),
        ("tanh", nn.Tanh),
        ("elu", nn.ELU),
        ("leaky_relu", nn.LeakyReLU),
        ("identity", nn.Identity),
    ],
)
@pytest.mark.parametrize(
    "norm, layer", [("layernorm", nn.LayerNorm), ("batchnorm", nn.BatchNorm1d)]
)
def test_each_hidden_layer_gets_its_own_normalization_activation_and_dropout(
    activation, cls, norm, layer
):
    net = OrdinalModel(2, 3, (7, 4), activation=activation, normalization=norm, dropout=0.2)
    assert list(map(type, net.feature_net)) == [nn.Linear, layer, cls, nn.Dropout] * 2
    assert net.feature_net[1] is not net.feature_net[5]
    assert net.feature_net[3].p == net.feature_net[7].p == 0.2


def test_residual_identity_carries_inputs_and_gradients_around_dropout():
    model = OrdinalModel(3, 4, (3, 3), residual=True, normalization="layernorm", dropout=0.5)
    for block in model.feature_net:
        assert isinstance(block.skip, nn.Identity)
        # Make the transformed path identically zero, keeping dropout active.
        nn.init.zeros_(block.branch[0].weight)
        nn.init.zeros_(block.branch[0].bias)
    x = torch.tensor([[1.5, -2.0, 4.0], [3.0, 0.0, -1.0]], requires_grad=True)
    result = model.shared_features(x)
    assert torch.equal(result, x)
    result.sum().backward()
    assert torch.equal(x.grad, torch.ones_like(x))


def test_residual_projection_adds_to_the_transformed_branch_after_activation():
    model = OrdinalModel(2, 3, (3,), residual=True, activation="relu")
    block = model.feature_net[0]
    assert isinstance(block.skip, nn.Linear) and block.skip.bias is None
    with torch.no_grad():
        block.skip.weight.copy_(torch.tensor([[1, 0], [0, 1], [1, 1]]))
        block.branch[0].weight.copy_(torch.tensor([[0, 1], [1, 0], [1, -1]]))
        block.branch[0].bias.zero_()
    x = torch.tensor([[-3.0, 2.0]])
    # [-3, 2, -1] + relu([2, -3, -5]). Negative coordinates survive the addition.
    result = model.shared_features(x)
    assert torch.equal(result, torch.tensor([[-1.0, 2.0, -1.0]]))
    result.sum().backward()
    torch.testing.assert_close(block.skip.weight.grad, x.expand(3, 2))
    assert block.branch[0].weight.grad.abs().sum() > 0


def test_embeddings_replace_raw_columns_in_place_and_share_one_gate_per_feature():
    model = OrdinalModel(
        4, 3, (), embeddings={3: (2, 1), 1: (2, 3)}, feature_gates=[2, 1], dtype=torch.float64
    )
    assert model.feature_gates == (2, 1)
    assert torch.equal(model.gate_logits.detach(), torch.zeros(2, dtype=torch.float64))
    assert all(p.dtype == torch.float64 for p in model.parameters())
    with torch.no_grad():
        model.embedding_layers["1"].weight[:2].copy_(torch.tensor([[4, 8, 12], [8, 12, 16]]))
        model.embedding_layers["3"].weight[:2].copy_(torch.tensor([[2], [3]]))
        model.gate_logits.copy_(torch.logit(torch.tensor([0.5, 0.25], dtype=torch.float64)))
        model.feature_mean.copy_(torch.tensor([1_700_000_000, 1, 2, 2]))
        model.feature_scale.copy_(torch.tensor([2, 9, 2, 9]))
    x = torch.tensor([[1_700_000_001, 1, 10, 0], [1_700_000_002, 2, 6, 1]], dtype=torch.float64)
    expected = x.new_tensor([[0.5, 2, 3, 4, 2, 2], [1, 0, 0, 0, 1, 3]])
    encoded = model.shared_features(x)
    torch.testing.assert_close(encoded, expected)
    assert model(x).shape == (2, 3)
    encoded.sum().backward()
    assert torch.all(model.gate_logits.grad != 0)
    grad = model.embedding_layers["1"].weight.grad
    assert torch.all(grad[1] != 0)
    assert torch.all(grad[2] == 0)  # Unknown levels have a fixed zero representation.


def test_adjacent_all_categorical_inputs_need_no_numeric_column():
    model = OrdinalModel(2, 3, (), embeddings={1: (3, 4), 0: (4, 2)}, feature_gates=True)
    assert model.feature_gates == (0, 1)
    assert model.shared_features(torch.tensor([[0, 1]])).shape == (1, 6)
    assert torch.all(model.shared_features(torch.tensor([[4, 3]])) == 0)


@pytest.mark.parametrize("head", list(HEADS))
def test_configurable_encoder_backpropagates_through_every_head(head):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(18)
        model = OrdinalModel(
            3,
            4,
            8,
            head,
            n_layers=2,
            activation="gelu",
            normalization="layernorm",
            dropout=0.2,
            feature_gates=True,
            embeddings={0: (3, 4)},
        )
        x = torch.randn(12, 3)
        x[:, 0] = torch.arange(12) % 3
        log_p = model(x)
        torch.nn.functional.nll_loss(log_p, torch.arange(12) % 4).backward()
    for param in (
        model.gate_logits,
        model.embedding_layers["0"].weight,
        model.feature_net[0].weight,
    ):
        assert torch.isfinite(param.grad).all() and param.grad.abs().sum() > 0
    model.eval()
    assert torch.equal(model(x), model(x))


@pytest.mark.parametrize("code", [-1.0, 1.1, 3, np.nan, np.inf])
def test_embedding_codes_are_checked_before_lookup(code):
    model = OrdinalModel(2, 3, embeddings={1: (2, 4)})
    with pytest.raises(ValueError, match="column 1 requires integer codes"):
        model(torch.tensor([[1.0, code]]))


@pytest.mark.parametrize(
    "kwargs, error",
    [
        ({"hidden_dims": [1, -1]}, "hidden_dims"),
        ({"hidden_dims": 2.5}, "hidden_dims"),
        ({"hidden_dims": True}, "hidden_dims"),
        ({"n_layers": -1}, "n_layers"),
        ({"n_layers": 2, "hidden_dims": (7, 5, 3)}, "n_layers"),
        ({"normalization": "bad"}, "normalization"),
        ({"activation": "bad"}, "activation"),
        ({"dropout": -0.1}, "dropout"),
        ({"dropout": 1}, "dropout"),
        ({"dropout": float("nan")}, "dropout"),
        ({"dropout": True}, "dropout"),
        ({"residual": "true"}, "residual"),
        ({"residual": True, "n_layers": 0}, "at least one hidden layer"),
        ({"dropout": 0.1, "hidden_dims": ()}, "at least one hidden layer"),
        ({"normalization": "batchnorm", "n_layers": 0}, "at least one hidden layer"),
        ({"feature_gates": [0, 0]}, "duplicate"),
        ({"feature_gates": [3]}, "out of range"),
        ({"feature_gates": [-1]}, "feature_gates"),
        ({"embeddings": {1: 2}}, "pair"),
        ({"embeddings": {1: (1, 0)}}, "width"),
        ({"embeddings": {1: (0, 2)}}, "levels"),
        ({"embeddings": {3: (4, 2)}}, "out of range"),
    ],
)
def test_reject_invalid_architectures(kwargs, error):
    with pytest.raises(ValueError, match=error):
        OrdinalModel(3, 4, **kwargs)
