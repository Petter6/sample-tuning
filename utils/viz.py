import matplotlib.pyplot as plt
import torch

device = "cuda" if torch.cuda.is_available() else "cpu"


def viz_adaptation(orig_img, adapt_img, epoch):
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)

    orig_denorm = (orig_img.cpu() * std + mean).clamp(0, 1)
    adapt_denorm = (adapt_img.cpu() * std + mean).clamp(0, 1)

    # vergelijkingsplot
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    axes[0].imshow(orig_denorm.detach().permute(1, 2, 0))
    axes[0].set_title("Original Image")
    axes[0].axis("off")
    axes[1].imshow(adapt_denorm.detach().permute(1, 2, 0))
    axes[1].set_title("Adapted Image")
    axes[1].axis("off")
    plt.savefig(f"comparison_epoch.png", bbox_inches="tight")
    plt.close()
