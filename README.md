# Skin Lesion Segmentation — U-Net vs Attention, Dice vs Focal Tversky

PyTorch segmentation of dermoscopic skin lesions on the ISIC 2018 dataset,
comparing architectures and loss functions under one fixed protocol.

This project applies and evaluates the idea of Abraham & Khan,
*"A Novel Focal Tversky Loss Function With Improved Attention U-Net for
Lesion Segmentation"* (IEEE ISBI 2019): focal Tversky loss trades precision
for recall, which matters clinically because missing lesion tissue is worse
than slightly over-segmenting the border.

## Results (test set, 555 images)

| Model | Loss | Dice | IoU | Precision | Recall |
|---|---|---|---|---|---|
| U-Net (ResNet34 encoder) | Dice + BCE | **0.897** | **0.830** | **0.915** | 0.910 |
| U-Net (ResNet34 encoder) | Focal Tversky | 0.887 | 0.813 | 0.876 | **0.933** |
| MAnet (attention, ResNet34) | Focal Tversky | 0.890 | 0.818 | 0.884 | 0.929 |

**Reading the table honestly:** Dice+BCE wins on overall overlap, while
focal Tversky does exactly what the paper predicts — it raises recall
(0.910 → 0.933), catching more lesion tissue at the cost of precision.
For a screening aid, that trade-off can be the right one.

![Sample predictions](assets/predictions.png)

## Setup

- **Data:** ISIC 2018 segmentation (processed Kaggle version, 256×256),
  train 2,585 / val 554 / test 555. Fixed split, same for every run.
- **Models:** `segmentation_models_pytorch` U-Net and MAnet,
  ImageNet-pretrained ResNet34 encoder.
- **Training:** AdamW, lr 1e-3 cosine decay, 30 epochs, batch 16,
  augmentation (flips, rotations, brightness), best checkpoint by val Dice.
- **Metrics:** per-image Dice, IoU, precision, recall at threshold 0.5.

## Reproduce

Training ran on Kaggle (Tesla T4):
https://www.kaggle.com/code/mahmoudelkholy72/skin-lesion-segmentation-unet-attention

```bash
pip install -r requirements.txt
python src/train.py   # expects the dataset under /kaggle/input
```

## Repository structure

```
src/          clean Python modules
  config.py     settings, seed, dataset location
  dataset.py    ISIC 2018 loading + augmentation
  losses.py     Dice+BCE and Focal Tversky losses
  model.py      U-Net / MAnet builders (ResNet34 encoder)
  evaluate.py   Dice, IoU, precision, recall
  visualize.py  sample-prediction figure
  train.py      trains all three experiments, saves results
notebooks/    the same experiment as a Kaggle notebook
results/      results.json with val/test metrics
assets/       sample predictions figure
```

## Related work by the author

- HAM10000 skin lesion classification — comparative study with zero-leakage
  grouped splits and bootstrap validation:
  https://github.com/Mahmoud7722/-ham10000-skin-lesion-classification
- PCB surface defect detection (YOLO + ONNX):
  https://github.com/Mahmoud7722/pcb-defect-detection
- PPE helmet & vest detection (YOLOv8, live demo):
  https://github.com/Mahmoud7722/Safety-Helmet-Vest-Detection-Using-YOLOv8

## References

1. Abraham, N. & Khan, N. M. A Novel Focal Tversky Loss Function With
   Improved Attention U-Net for Lesion Segmentation. *IEEE ISBI 2019*.
   arXiv:1810.07842.
2. Codella, N. et al. Skin Lesion Analysis Toward Melanoma Detection:
   A Challenge at the 2018 International Symposium on Biomedical Imaging
   (ISBI), Hosted by the International Skin Imaging Collaboration (ISIC).
   arXiv:1902.03368.
3. Ronneberger, O., Fischer, P. & Brox, T. U-Net: Convolutional Networks
   for Biomedical Image Segmentation. *MICCAI 2015*. arXiv:1505.04597.
4. Oktay, O. et al. Attention U-Net: Learning Where to Look for the
   Pancreas. *MIDL 2018*. arXiv:1804.03999.

*Research/education only — not a medical device and not for diagnosis.*
