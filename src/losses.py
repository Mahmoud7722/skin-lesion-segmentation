"""Loss functions: Dice+BCE baseline vs Focal Tversky (Abraham & Khan, 2019)."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceBCELoss(nn.Module):
    """Dice loss + binary cross-entropy. The standard baseline."""

    def forward(self, logits, target):
        probs = torch.sigmoid(logits)
        intersection = (probs * target).sum(dim=(1, 2, 3))
        dice = 1 - (2 * intersection + 1) / (
            probs.sum(dim=(1, 2, 3)) + target.sum(dim=(1, 2, 3)) + 1
        )
        return dice.mean() + F.binary_cross_entropy_with_logits(logits, target)


class FocalTverskyLoss(nn.Module):
    """Focal Tversky loss (Abraham & Khan, IEEE ISBI 2019).

    alpha weights false negatives, beta weights false positives.
    alpha > beta punishes missed lesion tissue more, which raises recall.
    gamma focuses learning on hard examples.
    """

    def __init__(self, alpha=0.7, beta=0.3, gamma=4 / 3):
        super().__init__()
        self.alpha, self.beta, self.gamma = alpha, beta, gamma

    def forward(self, logits, target):
        probs = torch.sigmoid(logits)
        tp = (probs * target).sum(dim=(1, 2, 3))
        fp = (probs * (1 - target)).sum(dim=(1, 2, 3))
        fn = ((1 - probs) * target).sum(dim=(1, 2, 3))
        tversky_index = (tp + 1) / (tp + self.alpha * fn + self.beta * fp + 1)
        return ((1 - tversky_index) ** self.gamma).mean()


def build_loss(name):
    if name == "dice_bce":
        return DiceBCELoss()
    if name == "focal_tversky":
        return FocalTverskyLoss()
    raise ValueError(f"Unknown loss: {name}")
