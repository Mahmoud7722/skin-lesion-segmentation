"""Per-image segmentation metrics: Dice, IoU, precision, recall."""
import numpy as np
import torch
from torch.utils.data import DataLoader

from config import BATCH_SIZE, DEVICE


@torch.no_grad()
def evaluate(model, dataset):
    """Mean per-image metrics at threshold 0.5."""
    model.eval()
    dices, ious, precisions, recalls = [], [], [], []
    for images, masks in DataLoader(dataset, batch_size=BATCH_SIZE):
        predictions = (
            torch.sigmoid(model(images.to(DEVICE))) > 0.5
        ).float().cpu()
        for i in range(len(images)):
            pred, truth = predictions[i, 0], masks[i, 0]
            tp = (pred * truth).sum()
            fp = (pred * (1 - truth)).sum()
            fn = ((1 - pred) * truth).sum()
            dices.append((2 * tp / (2 * tp + fp + fn + 1e-9)).item())
            ious.append((tp / (tp + fp + fn + 1e-9)).item())
            precisions.append((tp / (tp + fp + 1e-9)).item())
            recalls.append((tp / (tp + fn + 1e-9)).item())
    return {
        "dice": float(np.mean(dices)),
        "iou": float(np.mean(ious)),
        "precision": float(np.mean(precisions)),
        "recall": float(np.mean(recalls)),
    }
