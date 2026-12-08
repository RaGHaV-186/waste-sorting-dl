"""Neural networks for E1-E2, same style as the lecture code."""
import torch.nn as nn


class MLP(nn.Module):
    """E1: plain fully connected net on raw pixels (64x64x3 = 12,288 inputs)."""
    def __init__(self, n_in=64 * 64 * 3, n_out=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(n_in, 256), nn.ReLU(),
            nn.Linear(256, 64), nn.ReLU(),
            nn.Linear(64, n_out))

    def forward(self, x):
        return self.net(x)


class SimpleCNN(nn.Module):
    """E2: 4 conv blocks (conv -> ReLU -> maxpool), 224 -> 112 -> 56 -> 28 -> 14, then classifier."""
    def __init__(self, n_out=1):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 14 * 14, 64), nn.ReLU(),
            nn.Linear(64, n_out))

    def forward(self, x):
        return self.classifier(self.features(x))
