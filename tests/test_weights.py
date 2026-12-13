"""Row weights in the losses and in fit, and fit's progress output."""

import numpy as np
import pytest
import torch

from flexible_ordinal import LOSSES, fit

CLASSES = ("low", "mid", "high")


def _log_probs(rows=12, n_classes=4, seed=0):
    generator = torch.Generator().manual_seed(seed)
    logits = torch.randn(rows, n_classes, generator=generator, dtype=torch.float64)
    ranks = torch.randint(0, n_classes, (rows,), generator=generator)
    return torch.log_softmax(logits, dim=1), ranks


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(11)
    X = rng.normal(size=(300, 3))
    latent = X[:, 0] - 0.5 * X[:, 1] + rng.logistic(size=300)
    y = np.asarray(CLASSES)[np.digitize(latent, [-0.7, 0.7])]
    return X[:200], y[:200], X[200:], y[200:]


@pytest.mark.parametrize("name", sorted(LOSSES))
def test_integer_weights_equal_repeated_rows(name):
    log_p, ranks = _log_probs()
    counts = torch.tensor([0, 1, 2, 3] * 3, dtype=torch.float64)
    repeated = torch.repeat_interleave(torch.arange(12), counts.long())
    loss = LOSSES[name]
    torch.testing.assert_close(loss(log_p, ranks, counts), loss(log_p[repeated], ranks[repeated]))


@pytest.mark.parametrize("name", sorted(LOSSES))
def test_weights_are_relative_and_unit_weights_change_nothing(name):
    log_p, ranks = _log_probs()
    loss = LOSSES[name]
    w = torch.linspace(0.5, 3.0, 12, dtype=torch.float64)
    torch.testing.assert_close(loss(log_p, ranks, w), loss(log_p, ranks, 7.0 * w))
    torch.testing.assert_close(
        loss(log_p, ranks, torch.ones(12, dtype=torch.float64)), loss(log_p, ranks)
    )


def test_unit_weights_reproduce_the_unweighted_fit(data):
    X, y, V, v = data
    options = {"classes": CLASSES, "hidden_dims": (4,), "epochs": 5, "seed": 2}
    plain = fit(X, y, V, v, **options)
    weighted = fit(
        X, y, V, v, sample_weight=np.ones(len(X)), sample_weight_valid=np.ones(len(V)), **options
    )
    np.testing.assert_allclose(
        weighted.predictor.predict_proba(V), plain.predictor.predict_proba(V), atol=1e-5
    )
    assert weighted.best_epoch == plain.best_epoch


def test_validation_weights_define_the_selection_score(data):
    X, y, V, v = data
    w_valid = np.random.default_rng(0).uniform(0, 2, size=len(V))
    w_valid[:10] = 0.0
    result = fit(
        X, y, V, v, classes=CLASSES, hidden_dims=(4,), epochs=8, seed=0, sample_weight_valid=w_valid
    )
    log_p = result.predictor.predict_log_proba(V)
    ranks = np.array([CLASSES.index(label) for label in v])
    expected = np.average(-log_p[np.arange(len(v)), ranks], weights=w_valid)
    assert result.history[result.best_epoch - 1]["valid_nll"] == pytest.approx(expected, rel=1e-5)


def test_training_weights_change_the_fit(data):
    X, y, V, v = data
    w = np.where(y == "high", 5.0, 1.0)
    # Validation rows share the training weights, so both fits select the
    # converged model for their own objective.
    w_valid = np.where(v == "high", 5.0, 1.0)
    options = {
        "classes": CLASSES,
        "hidden_dims": (),
        "epochs": 150,
        "patience": 150,
        "learning_rate": 0.05,
        "seed": 0,
    }
    plain = fit(X, y, V, v, **options).predictor.predict_proba(V)
    weighted = fit(
        X, y, V, v, sample_weight=w, sample_weight_valid=w_valid, **options
    ).predictor.predict_proba(V)
    # Upweighting the top category raises its predicted share.
    assert weighted[:, 2].mean() > plain[:, 2].mean() + 0.1


def test_minibatches_with_no_weight_are_skipped(data):
    X, y, V, v = data
    w = np.zeros(len(X))
    for label in CLASSES:
        w[np.flatnonzero(y == label)[:3]] = 1.0
    result = fit(
        X, y, V, v, classes=CLASSES, hidden_dims=(), epochs=3, batch_size=2, sample_weight=w
    )
    assert np.isfinite([row["train_nll"] for row in result.history]).all()


def test_a_category_with_no_training_weight_is_rejected(data):
    X, y, V, v = data
    w = np.where(y == "mid", 0.0, 1.0)
    with pytest.raises(ValueError, match="positive weight; missing from y_train: \\['mid'\\]"):
        fit(X, y, V, v, classes=CLASSES, sample_weight=w)


@pytest.mark.parametrize(
    ("weights", "message"),
    [
        (lambda n: -np.ones(n), "finite and nonnegative"),
        (lambda n: np.full(n, np.nan), "finite and nonnegative"),
        (lambda n: np.zeros(n), "positive total"),
        (lambda n: np.ones(n - 1), "one weight per row"),
        (lambda n: np.array(["a"] * n), "numeric"),
    ],
)
def test_invalid_weights_are_rejected(data, weights, message):
    X, y, V, v = data
    with pytest.raises(ValueError, match=message):
        fit(X, y, V, v, classes=CLASSES, sample_weight=weights(len(X)))
    with pytest.raises(ValueError, match=f"sample_weight_valid.*{message}"):
        fit(X, y, V, v, classes=CLASSES, sample_weight_valid=weights(len(V)))


def test_verbose_prints_every_n_epochs_and_a_summary(data, capsys):
    X, y, V, v = data
    fit(X, y, V, v, classes=CLASSES, hidden_dims=(), epochs=4, patience=10, verbose=2)
    lines = capsys.readouterr().out.splitlines()
    assert [line.split(":")[0] for line in lines[:2]] == ["Epoch    2", "Epoch    4"]
    assert lines[2].startswith("Stopped after 4 epochs (max_epochs); restored epoch")
    assert len(lines) == 3


def test_silent_by_default(data, capsys):
    X, y, V, v = data
    fit(X, y, V, v, classes=CLASSES, hidden_dims=(), epochs=2)
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("verbose", [-1, 1.5])
def test_invalid_verbose_is_rejected(data, verbose):
    X, y, V, v = data
    with pytest.raises(ValueError, match="verbose"):
        fit(X, y, V, v, classes=CLASSES, epochs=1, verbose=verbose)


# -- minibatch weighting -----------------------------------------------------------


@pytest.mark.parametrize("name", sorted(LOSSES))
def test_minibatches_average_to_the_weighted_training_risk(name):
    """Row-count-weighted minibatch losses over a partition equal the full weighted mean.

    The identity holds at fixed parameters for both the loss and its gradient, with
    singleton batches, a zero-weight batch, and weights spanning six orders of
    magnitude. Normalizing each batch by its own total weight would break it.
    """
    from flexible_ordinal.train import _minibatch_objective

    generator = torch.Generator().manual_seed(4)
    logits = torch.randn(12, 4, generator=generator, dtype=torch.float64, requires_grad=True)
    ranks = torch.randint(0, 4, (12,), generator=generator)
    w = torch.tensor(
        [1e-3, 1e3, 0.0, 0.0, 2.0, 1.0, 5.0, 1e-3, 7.0, 3.0, 1e2, 1.0], dtype=torch.float64
    )
    relative = w / w.mean()
    loss = LOSSES[name]

    full = loss(torch.log_softmax(logits, dim=1), ranks, w)
    (full_grad,) = torch.autograd.grad(full, logits)

    total = torch.zeros((), dtype=torch.float64)
    for rows in torch.arange(12).split([1, 1, 2, 3, 5]):  # rows 2 and 3 have zero weight
        if relative[rows].sum() == 0:
            continue  # fit skips such a batch; its contribution is zero
        log_p = torch.log_softmax(logits[rows], dim=1)
        batch = _minibatch_objective(loss, log_p, ranks[rows], relative[rows])
        total = total + len(rows) / 12 * batch
    (total_grad,) = torch.autograd.grad(total, logits)

    torch.testing.assert_close(total, full)
    torch.testing.assert_close(total_grad, full_grad)


def test_weights_still_matter_with_one_row_per_batch():
    """Normalizing within a one-row batch used to cancel every positive weight."""
    X = np.array([[-1.0], [-0.5], [0.0], [0.5], [1.0], [1.5], [2.0]])
    y = np.array([0, 1, 0, 1, 1, 0, 2])

    def forecast(scale):
        result = fit(
            X, y, X, y, classes=(0, 1, 2), hidden_dims=(), epochs=1, batch_size=1,
            optimizer="sgd", learning_rate=0.1, weight_decay=0.0, standardize=False,
            sample_weight=np.where(y == 1, scale, 1.0),
        )  # fmt: skip
        return result.predictor.predict_proba(np.zeros((1, 1)))[0]

    assert forecast(16.0)[1] > forecast(1.0)[1] + 0.02  # identical before the fix
