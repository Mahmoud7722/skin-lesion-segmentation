"""Dataset loading and augmentation for ISIC 2018 segmentation."""
import glob
import os
import random

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from config import IMAGE_SIZE


class SkinLesionDataset(Dataset):
    """Images + binary lesion masks for one split (train / val / test)."""

    def __init__(self, root, split, augment=False):
        self.augment = augment
        masks = {
            os.path.splitext(os.path.basename(m))[0]: m
            for m in glob.glob(os.path.join(root, split, "masks", "*"))
        }
        self.pairs = [
            (img, masks[os.path.splitext(os.path.basename(img))[0]])
            for img in sorted(glob.glob(os.path.join(root, split, "images", "*")))
            if os.path.splitext(os.path.basename(img))[0] in masks
        ]

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        image_path, mask_path = self.pairs[index]
        image = np.array(
            Image.open(image_path).convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE)),
            dtype=np.float32,
        ) / 255.0
        mask = np.array(
            Image.open(mask_path).convert("L").resize(
                (IMAGE_SIZE, IMAGE_SIZE), Image.NEAREST
            ),
            dtype=np.float32,
        )
        mask = (mask > 127).astype(np.float32)

        if self.augment:
            image, mask = self._augment(image, mask)

        return (
            torch.tensor(image).permute(2, 0, 1),
            torch.tensor(mask).unsqueeze(0),
        )

    @staticmethod
    def _augment(image, mask):
        if random.random() < 0.5:  # horizontal flip
            image, mask = image[:, ::-1].copy(), mask[:, ::-1].copy()
        if random.random() < 0.5:  # vertical flip
            image, mask = image[::-1].copy(), mask[::-1].copy()
        rotations = random.randint(0, 3)
        if rotations:
            image = np.rot90(image, rotations).copy()
            mask = np.rot90(mask, rotations).copy()
        if random.random() < 0.5:  # brightness / contrast jitter
            image = np.clip(
                image * random.uniform(0.85, 1.15) + random.uniform(-0.05, 0.05),
                0, 1,
            )
        return image, mask
