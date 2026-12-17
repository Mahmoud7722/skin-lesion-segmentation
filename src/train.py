"""Train and compare the three experiments, then save results + figure.

Run on Kaggle (GPU) or locally with the ISIC 2018 dataset available:
    python src/train.py
"""
import json
import os

import torch
from torch.utils.data import DataLoader

from config import (
    BATCH_SIZE, DEVICE, EPOCHS, EXPERIMENTS, LEARNING_RATE, SEED,
    find_dataset_root, set_seed,
)
from dataset import SkinLesionDataset
from evaluate import evaluate
from losses import build_loss
from model import build_model
from visualize import save_prediction_figure

OUTPUT_DIR = "/kaggle/working" if os.path.isdir("/kaggle/working") else "results"


def train_one(architecture, loss_name, train_ds, val_ds, test_ds):
    """Train one experiment; keep the best checkpoint by validation Dice."""
    torch.manual_seed(SEED)
    model = build_model(architecture)
    loss_fn = build_loss(loss_name)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=EPOCHS
    )
    loader = DataLoader(
        train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=2
    )

    best_dice, best_state = 0.0, None
    for epoch in range(EPOCHS):
        model.train()
        for images, masks in loader:
            images, masks = images.to(DEVICE), masks.to(DEVICE)
            optimizer.zero_grad()
            loss = loss_fn(model(images), masks)
            loss.backward()
            optimizer.step()
        scheduler.step()

        val_metrics = evaluate(model, val_ds)
        if val_metrics["dice"] > best_dice:
            best_dice = val_metrics["dice"]
            best_state = {
                k: v.cpu().clone() for k, v in model.state_dict().items()
            }
        print(
            f"{architecture}+{loss_name} epoch {epoch + 1}/{EPOCHS} "
            f"val_dice={val_metrics['dice']:.4f} best={best_dice:.4f}",
            flush=True,
        )

    model.load_state_dict(best_state)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    torch.save(
        best_state, os.path.join(OUTPUT_DIR, f"{architecture}_{loss_name}.pth")
    )
    return {"val": evaluate(model, val_ds), "test": evaluate(model, test_ds)}


def main():
    set_seed()
    print("device:", DEVICE)
    root = find_dataset_root()
    print("dataset root:", root)

    train_ds = SkinLesionDataset(root, "train", augment=True)
    val_ds = SkinLesionDataset(root, "val")
    test_ds = SkinLesionDataset(root, "test")
    print("sizes:", len(train_ds), len(val_ds), len(test_ds))

    results = {}
    for architecture, loss_name in EXPERIMENTS:
        results[f"{architecture}+{loss_name}"] = train_one(
            architecture, loss_name, train_ds, val_ds, test_ds
        )
        print("RESULT", architecture, loss_name,
              json.dumps(results[f"{architecture}+{loss_name}"]), flush=True)

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(os.path.join(OUTPUT_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    print("ALL_RESULTS", json.dumps(results, indent=2))

    # Sample predictions from the attention model
    model = build_model("manet")
    model.load_state_dict(torch.load(
        os.path.join(OUTPUT_DIR, "manet_focal_tversky.pth"),
        map_location=DEVICE,
    ))
    save_prediction_figure(
        model, test_ds, os.path.join(OUTPUT_DIR, "predictions.png")
    )
    print("done")


if __name__ == "__main__":
    main()
