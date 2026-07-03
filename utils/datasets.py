PROMPTS_ROOT = "./prompts"
import pandas as pd
import os
import os.path as osp
from typing import List
import torch
from torchvision.transforms.functional import InterpolationMode, rotate as torch_rotate
from torchvision import transforms
from torch.utils.data import Dataset
from PIL import Image
from typing import Optional, Callable, List
from torchvision.datasets import ImageFolder


def apply_rotation(im: torch.Tensor, angle: float) -> torch.Tensor:
    """Rotate an image by the given angle.

    Args:
        im: Input image tensor, shape (N, C, H, W)
        angle: Rotation angle in degrees

    Returns:
        Rotated image tensor of size 224x224
    """
    assert im.dim() == 4, "Input image must be a 4D tensor (N, C, H, W)"
    assert (
        im.size(1) == 3
    ), f"Input image must have 3 channels (RGB), got shape {im.shape}"

    padding = int(
        224 * 0.4
    )  # Excessively large padding to ensure no cropping after rotation
    impad = transforms.Pad(padding, padding_mode="edge")(im)
    impadrot = torch_rotate(impad, angle, interpolation=InterpolationMode.BILINEAR)
    return transforms.CenterCrop(224)(impadrot)


def apply_chrom(im: torch.Tensor, chrom: torch.Tensor) -> torch.Tensor:
    """Apply chrominance transformation to an image.

    Args:
        im: Input image tensor (N, 3, H, W)
        chrom: Chrominance values tensor (2,)

    Returns:
        Transformed image tensor
    """
    assert im.dim() == 4, "Input image must be a 4D tensor (N, C, H, W)"
    assert (
        im.size(1) == 3
    ), f"Input image must have 3 channels (RGB), got shape {im.shape}"
    assert (
        chrom.dim() == 1 and chrom.size(0) == 2
    ), f"Chrominance must be a 1D tensor of size 2, got shape {chrom.shape}"

    L_rgb = torch.tensor(
        [torch.exp(-chrom[0]), 1, torch.exp(-chrom[1])], device=im.device
    ).float()
    L_rgb = L_rgb / L_rgb.norm()
    im = im * L_rgb[:, None, None]
    return im


def load_prompts(datasetname: str) -> List[str]:
    """Load text prompts from CSV file.

    Args:
        datasetname: Name of the dataset

    Returns:
        List of text prompts

    Raises:
        FileNotFoundError: If prompts file doesn't exist
    """
    prompt_path = osp.join(PROMPTS_ROOT, f"{datasetname}_prompts.csv")
    if not os.path.exists(prompt_path):
        raise FileNotFoundError(f"Prompts file not found: {prompt_path}")
    return list(pd.read_csv(prompt_path)["prompt"].values)


base_trans = transforms.Compose([transforms.Resize((384, 384)), transforms.ToTensor()])


class HandenDataset(Dataset):
    def __init__(self, img_dir):
        self.img_dir = img_dir

        # collect all image paths
        self.images = [
            os.path.join(img_dir, f)
            for f in os.listdir(img_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        image = Image.open(img_path).convert("RGB")
        label = 0
        return base_trans(image), label


CORRUPTIONS = [
    "frost",
    "snow",
    "fog",
    "brightness",
    "contrast",
    "elastic_transform",
    "frost",
    "gaussian_blur",
    "gaussian_noise",
    "impulse_noise",
    "jpeg_compression",
    "pixelate",
    "saturate",
    "shot_noise",
    "spatter",
    "speckle_noise",
]


class ImagenetC(ImageFolder):
    def __init__(
        self,
        root: str,
        corruption: str,
        severity: int = 5,
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
    ):
        assert corruption in CORRUPTIONS, (
            f"Unknown corruption '{corruption}'. " f"Choose from: {CORRUPTIONS}"
        )
        assert 1 <= severity <= 5, "Severity must be between 1 and 5"

        path = os.path.join(root, corruption, str(severity))
        super().__init__(path, transform=transform, target_transform=target_transform)

        self.corruption = corruption
        self.severity = severity
