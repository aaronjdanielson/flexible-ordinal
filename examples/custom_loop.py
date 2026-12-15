"""Put an ordinal head on a convolutional network and train it in your own PyTorch loop.

`fit` and `OrdinalClassifier` train on dense 2D rows. For images, sequences or any
other batch format, combine a head from HEADS with your own network and a loss
from LOSSES. The images here are simulated: each one shows a bright spot through
noise, and its severity grade depends on the size of the spot.
"""

import argparse
import copy
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from flexible_ordinal import HEADS, LOSSES, calibration, score_predictions

GRADES = ["none", "mild", "moderate", "severe"]
SIZE = 16


def simulate(n, rng):
    """Noisy 16x16 images of one spot; a grader's noisy reading of its radius sets the grade."""
    radius = rng.uniform(0.5, 5.0, n)
    centre = rng.uniform(4, SIZE - 4, (n, 2))
    rows, cols = np.meshgrid(np.arange(SIZE), np.arange(SIZE), indexing="ij")
    distance2 = (rows - centre[:, 0, None, None]) ** 2 + (cols - centre[:, 1, None, None]) ** 2
    images = np.exp(-distance2 / (2 * radius[:, None, None] ** 2))
    images += rng.normal(0.0, 0.3, images.shape)
    grade = np.digitize(radius + rng.normal(0.0, 0.4, n), [1.6, 2.8, 4.0])
    return torch.as_tensor(images[:, None], dtype=torch.float32), torch.as_tensor(grade)


class Grader(nn.Module):
    """Convolutional features followed by an ordinal head."""

    def __init__(self, head, n_classes):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
        )
        # Every head maps (batch, in_features) to (batch, n_classes) log probabilities.
        self.head = HEADS[head](in_features=16, n_classes=n_classes)

    def forward(self, images):
        return self.head(self.features(images))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--head", default="proportional_odds", choices=sorted(HEADS))
    parser.add_argument("--loss", default="nll", choices=sorted(LOSSES))
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    # Targets are integer ranks: 0 for the lowest grade up to K - 1 for the highest.
    images, ranks = simulate(3000, rng)
    train, valid, test = slice(0, 2000), slice(2000, 2500), slice(2500, 3000)
    loader = DataLoader(TensorDataset(images[train], ranks[train]), batch_size=64, shuffle=True)

    network = Grader(args.head, len(GRADES))
    optimizer = torch.optim.Adam(network.parameters(), lr=3e-3)
    loss_fn = LOSSES[args.loss]  # loss(log_p, ranks, sample_weight=None)

    def validation_nll():
        network.eval()
        with torch.no_grad():
            return LOSSES["nll"](network(images[valid]), ranks[valid]).item()

    # Early stopping on validation NLL: keep the weights from the best epoch.
    best_nll, best_epoch, best_state, patience = float("inf"), 0, None, 8
    for epoch in range(1, 201):
        network.train()
        for batch_images, batch_ranks in loader:
            optimizer.zero_grad()
            loss_fn(network(batch_images), batch_ranks).backward()
            optimizer.step()
        nll = validation_nll()
        if nll < best_nll - 1e-4:
            best_nll, best_epoch, best_state = nll, epoch, copy.deepcopy(network.state_dict())
        elif epoch - best_epoch >= patience:
            break
    network.load_state_dict(best_state)
    print(f"{args.head} head, {args.loss} loss: validation NLL {best_nll:.4f}, epoch {best_epoch}")

    # Score the test images with the package's metrics, using the grade labels.
    network.eval()
    with torch.no_grad():
        log_p = network(images[test]).double().numpy()
    labels = np.asarray(GRADES)[ranks[test].numpy()]
    print("Test scores:", score_predictions(log_p, labels, classes=GRADES))
    table = calibration(log_p, labels, classes=GRADES)
    print(
        f"Cumulative ECE {table['cumulative_ece']:.4f}, class-wise ECE {table['classwise_ece']:.4f}"
    )
    print("Probabilities for two test images:", np.exp(log_p[:2]).round(3), sep="\n")

    # Save and restore the weights as for any PyTorch module.
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "grader.pt"
        torch.save(network.state_dict(), path)
        restored = Grader(args.head, len(GRADES))
        restored.load_state_dict(torch.load(path, weights_only=True))
        restored.eval()
        with torch.no_grad():
            torch.testing.assert_close(restored(images[test]), network(images[test]))


if __name__ == "__main__":
    main()
