"""Sample prediction figure: image / ground truth / prediction."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

from config import DEVICE


def save_prediction_figure(model, dataset, output_path, samples=4):
    model.eval()
    fig, axes = plt.subplots(samples, 3, figsize=(9, 3 * samples))
    for i in range(samples):
        image, mask = dataset[i * 7]
        with torch.no_grad():
            prediction = (
                torch.sigmoid(model(image.unsqueeze(0).to(DEVICE))) > 0.5
            ).float().cpu()[0, 0]
        axes[i, 0].imshow(image.permute(1, 2, 0))
        axes[i, 0].set_title("image")
        axes[i, 1].imshow(mask[0], cmap="gray")
        axes[i, 1].set_title("ground truth")
        axes[i, 2].imshow(prediction, cmap="gray")
        axes[i, 2].set_title("prediction")
        for axis in axes[i]:
            axis.axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=120)
    plt.close(fig)
