"""MLP used for the structured-feature tasks (PRD figure 6: "MLP, PyTorch").

No BatchNorm: batch statistics would mix patients, which breaks per-sample DP-SGD
clipping and would make the output depend on what else is in the batch.
"""

from typing import Sequence

import torch
import torch.nn as nn


class TabularMLP(nn.Module):
    def __init__(self, in_features: int, num_classes: int = 2, hidden: Sequence[int] = (32,), dropout: float = 0.1) -> None:
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.hidden = list(hidden)
        layers = []
        width = in_features
        for size in hidden:
            layers += [nn.Linear(width, size), nn.ReLU(), nn.Dropout(dropout)]
            width = size
        layers.append(nn.Linear(width, num_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        self.eval()
        with torch.no_grad():
            return torch.softmax(self.forward(x), dim=-1)
