"""One network for both clinical questions: current stage and risk of dementia within 12 / 24 months.

Output: five logits per patient, [stage CN, stage MCI, stage AD, risk 12 m, risk 24 m]. The 24-month logit is the
12-month logit plus a non-negative step, so the 24-month risk is never below the 12-month risk. A plain tensor
output (not a tuple) keeps per-sample DP-SGD gradients (torch.func.vmap) and FedAvg unchanged.

No BatchNorm: batch statistics would mix patients, which breaks per-sample DP-SGD clipping.
"""

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

STAGE_OUTPUTS = 3
RISK_HORIZONS = (12, 24)


class UnifiedNet(nn.Module):
    arch = "unified"

    def __init__(self, in_features: int, num_classes: int = STAGE_OUTPUTS, hidden: Sequence[int] = (256, 128),
                 dropout: float = 0.3) -> None:
        super().__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.hidden = list(hidden)
        layers, width = [], in_features
        for size in hidden:
            layers += [nn.Linear(width, size), nn.ReLU(), nn.Dropout(dropout)]
            width = size
        self.body = nn.Sequential(*layers)
        self.stage = nn.Linear(width, num_classes)
        self.risk = nn.Linear(width, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.body(x)
        r = self.risk(h)
        risk24 = r[:, 0] + F.softplus(r[:, 1])
        return torch.cat([self.stage(h), r[:, :1], risk24.unsqueeze(1)], dim=1)


def unified_loss(logits: torch.Tensor, labels: torch.Tensor, stage_weights: torch.Tensor,
                 risk_pos_weights: torch.Tensor, reduction: str = "mean") -> torch.Tensor:
    """Class-weighted stage cross-entropy + masked, positive-weighted risk BCE.

    labels: (n, 3) float = [stage index, converted within 12 m, within 24 m]; a risk label < 0 is unknown
    (no follow-up, or not at risk) and contributes nothing.
    """
    stage = labels[:, 0].long()
    loss = F.cross_entropy(logits[:, :STAGE_OUTPUTS], stage, reduction="none") * stage_weights[stage]
    risk_y = labels[:, 1:]
    known = (risk_y >= 0).float()
    bce = F.binary_cross_entropy_with_logits(logits[:, STAGE_OUTPUTS:], risk_y.clamp(min=0),
                                             pos_weight=risk_pos_weights, reduction="none")
    loss = loss + (bce * known).sum(dim=1)
    return loss.mean() if reduction == "mean" else loss
