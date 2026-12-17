"""Model builders: U-Net and MAnet (attention), ResNet34 encoder."""
import segmentation_models_pytorch as smp

from config import DEVICE


def build_model(architecture):
    """architecture: 'unet' or 'manet' (attention). ImageNet-pretrained encoder."""
    model_class = smp.Unet if architecture == "unet" else smp.MAnet
    return model_class(
        encoder_name="resnet34",
        encoder_weights="imagenet",
        in_channels=3,
        classes=1,
    ).to(DEVICE)
