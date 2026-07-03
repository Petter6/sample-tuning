import torch
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageNet
from torchvision import transforms
from torchvision.transforms import v2
import torchvision.transforms.functional as TF
import matplotlib.pyplot as plt
import math

torch.manual_seed(42)
device = "cuda" if torch.cuda.is_available() else "cpu"

# [TO DO] put here your own imagenet dataset path 
dataset = ImageNet(
    "/home/petter/Documents/phd/dinodingen/clip_diff/data/imagenet",
    transform=transforms.ToTensor(),
)
pica = Subset(dataset, range(1))
dataloader = DataLoader(pica, 1)

save = True


# 1. gaussian blur
def gaussian_blur(image: torch.Tensor, perc: float) -> torch.Tensor:
    if perc == 0.0:
        pass
    else:
        gauss = transforms.GaussianBlur(kernel_size=21, sigma=perc * 10)
        image = gauss(image)
        image = torch.clip(image, 0, 1)

    if save:
        plt.imsave("exp/gaussian_blur.png", image[0].cpu().permute(1, 2, 0))

    return image


# 2. gaussian noise
def gaussian_noise(image: torch.Tensor, perc: float) -> torch.Tensor:
    if perc == 0.0:
        pass
    else:
        noise = v2.GaussianNoise(0, sigma=perc)
        image = noise(image)
        image = torch.clip(image, 0, 1)

    if save:
        plt.imsave("exp/gaussian_noise.png", image[0].cpu().permute(1, 2, 0))

    return image


# 3. JPEG
def jpeg(image: torch.Tensor, perc: float) -> torch.Tensor:
    if perc == 0.0:
        pass
    else:
        jpeg = v2.JPEG(quality=round((1 - perc + 0.01) * 100))
        image = (image * 255).to(torch.uint8).to("cpu")
        image = jpeg(image)
        image = (image / 255).to(torch.float32)
        image = torch.clip(image, 0, 1)

    if save:
        plt.imsave("exp/jpeg.png", image[0].cpu().permute(1, 2, 0))

    return image


# 4. shadows (brightness down)
def shadows(image: torch.Tensor, perc: float) -> torch.Tensor:
    image = TF.adjust_brightness(image, 1 - perc)

    if save:
        plt.imsave("exp/shadows.png", image[0].cpu().permute(1, 2, 0))

    return image


# 5. accents (brightness up)
def accents(image: torch.Tensor, perc: float) -> torch.Tensor:
    image = TF.adjust_brightness(image, 1 + perc)

    if save:
        plt.imsave("exp/accents.png", image[0].cpu().permute(1, 2, 0))

    return image


# 6. sharpness
def sharpness(image: torch.Tensor, perc: float) -> torch.Tensor:
    image = TF.adjust_sharpness(image, 1 + 10 * perc)

    if save:
        plt.imsave("exp/sharpness.png", image[0].cpu().permute(1, 2, 0))

    return image


# 7. contrast up
def contrast_up(image: torch.Tensor, perc: float) -> torch.Tensor:
    image = TF.adjust_contrast(image, 1 + perc)

    if save:
        plt.imsave("exp/contrast-up.png", image[0].cpu().permute(1, 2, 0))

    return image


# 8. contrast down
def contrast_down(image: torch.Tensor, perc: float) -> torch.Tensor:
    image = TF.adjust_contrast(image, 1 - perc)

    if save:
        plt.imsave("exp/contrast-down.png", image[0].cpu().permute(1, 2, 0))

    return image


# 0. saturation up 
def saturation_up(image: torch.Tensor, perc: float) -> torch.Tensor:
    image = TF.adjust_saturation(image, 1 + perc)

    if save:
        plt.imsave("exp/verzadiging-omhoog.png", image[0].cpu().permute(1, 2, 0))

    return image


# 10. saturation down 
def saturation_down(image: torch.Tensor, perc: float) -> torch.Tensor:
    image = TF.adjust_saturation(image, 1 - perc)

    if save:
        plt.imsave("exp/verzadiging-omlaag.png", image[0].cpu().permute(1, 2, 0))

    return image


# 11. hue up 
def hue_up(image: torch.Tensor, perc: float) -> torch.Tensor:
    image = TF.adjust_hue(image, (perc / 2))

    if save:
        plt.imsave("exp/hue-omhoog.png", image[0].cpu().permute(1, 2, 0))

    return image


# 12. hue down
def hue_down(image: torch.Tensor, perc: float) -> torch.Tensor:
    image = TF.adjust_hue(image, -(perc / 2))

    if save:
        plt.imsave("exp/hue-omlaag.png", image[0].cpu().permute(1, 2, 0))

    return image


# 13. vignette
def vignette(image: torch.Tensor, strength: float = 0.5) -> torch.Tensor:
    _, c, h, w = image.shape

    # Create normalized coordinate grids centered at 0
    y = torch.linspace(-1, 1, h)
    x = torch.linspace(-1, 1, w)
    Y, X = torch.meshgrid(y, x, indexing="ij")

    # Compute radial distance from center and create mask
    dist = torch.sqrt(X**2 + Y**2) / math.sqrt(2)  # normalize so corners = 1
    mask = 1 - strength * dist  # linear falloff
    mask = mask.clamp(0, 1)

    # Apply mask to all channels
    result = image * mask.to(image.device)

    if save:
        plt.imsave("exp/vignette.png", result[0].cpu().permute(1, 2, 0))

    return result


# 14. structure
def structure(image: torch.Tensor, strength: float = 0.5) -> torch.Tensor:
    """
    Enhances structural detail in an image using an unsharp mask technique.
    Boosts local contrast and edge definition without affecting global brightness.

    Args:
        image: Tensor of shape (C, H, W), values in [0, 1]
        strength: Controls enhancement intensity. 0 = no change, 1 = strong structure

    Returns:
        Enhanced tensor of same shape, clamped to [0, 1]
    """
    import torch.nn.functional as F

    _, C, H, W = image.shape

    # --- 1. Gaussian blur to get a low-frequency (blurry) version ---
    kernel_size = 9
    sigma = 2.0

    # Build 1D Gaussian kernel
    coords = torch.arange(kernel_size, dtype=image.dtype, device=image.device)
    coords -= kernel_size // 2
    gauss_1d = torch.exp(-(coords**2) / (2 * sigma**2))
    gauss_1d /= gauss_1d.sum()

    # Outer product → 2D kernel, then reshape for depthwise conv
    kernel_2d = gauss_1d[:, None] * gauss_1d[None, :]  # (k, k)
    kernel_4d = kernel_2d.unsqueeze(0).unsqueeze(0)  # (1, 1, k, k)
    kernel_4d = kernel_4d.expand(C, 1, kernel_size, kernel_size)  # (C, 1, k, k)

    # Pad to keep spatial size, then blur each channel independently
    pad = kernel_size // 2
    blurred = F.conv2d(image, kernel_4d, padding=pad, groups=C).squeeze(  # (1, C, H, W)
        0
    )  # (C, H, W)

    # --- 2. High-frequency detail layer (what the blur removed) ---
    detail = image - blurred  # values roughly in [-0.5, 0.5]

    # --- 3. Add scaled detail back → unsharp mask ---
    result = image + strength * detail

    result = result.clamp(0, 1)

    if save:
        plt.imsave("exp/structure.png", result[0].cpu().permute(1, 2, 0).numpy())

    return result


# 15. tint (groen)
def tint_green(image: torch.Tensor, strength: float = 0.3) -> torch.Tensor:
    image[:, 1] = (image[:, 1] * (1 + strength)).clamp(0, 1)  # boost G channel

    if save:
        plt.imsave("exp/tint-groen.png", image[0].cpu().permute(1, 2, 0).numpy())

    return image


# 16. tint (blauw)
def tint_blue(image: torch.Tensor, strength: float = 0.3) -> torch.Tensor:
    image[:, 2] = (image[:, 2] * (1 + strength)).clamp(0, 1)  # boost B channel

    if save:
        plt.imsave("exp/tint-blauw.png", image[0].cpu().permute(1, 2, 0).numpy())

    return image


# 17. tint (rood)
def tint_red(image: torch.Tensor, strength: float = 0.3) -> torch.Tensor:
    image[:, 0] = (image[:, 0] * (1 + strength)).clamp(0, 1)  # boost R channel

    if save:
        plt.imsave("exp/tint-rood.png", image[0].cpu().permute(1, 2, 0).numpy())

    return image

for images, label in dataloader:
    images = images.to(device)
    gaussian_blur(images, 1.0)
    gaussian_noise(images, 0.05)
    jpeg(images, 0.01)
    shadows(images, 0.9)
    accents(images, 0.5)
    sharpness(images, 1.0)
    contrast_up(images, 0.0)
    contrast_down(images, 0.5)
    saturation_up(images, 1.0)
    saturation_down(images, 1.0)
    hue_up(images, 1.0)
    hue_down(images, 1.0)
    vignette(images, 1.0)
    structure(images, 1.0)
    tint_blue(images, 1.0)
    tint_green(images, 1.0)
    tint_red(images, 1.0)
