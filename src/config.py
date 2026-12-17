"""Shared settings for the skin lesion segmentation experiments."""
import glob
import os
import random

import numpy as np
import torch

SEED = 42
IMAGE_SIZE = 256
BATCH_SIZE = 16
EPOCHS = 30
LEARNING_RATE = 1e-3
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# The three experiments compared in this project:
# (architecture, loss) — U-Net vs MAnet (attention), Dice+BCE vs Focal Tversky.
EXPERIMENTS = [
    ("unet", "dice_bce"),
    ("unet", "focal_tversky"),
    ("manet", "focal_tversky"),
]


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def find_dataset_root():
    """Locate the ISIC 2018 folders (Kaggle input layout)."""
    candidates = (
        glob.glob("/kaggle/input/**/ISIC2018", recursive=True)
        + glob.glob("/kaggle/input/**/isic2018", recursive=True)
        + glob.glob("/kaggle/input/**/ISIC_2018*", recursive=True)
    )
    for root in candidates:
        if os.path.isdir(os.path.join(root, "train", "images")):
            return root
    for images_dir in glob.glob("/kaggle/input/**/train/images", recursive=True):
        return os.path.dirname(os.path.dirname(images_dir))
    raise FileNotFoundError("ISIC 2018 dataset not found under /kaggle/input")
