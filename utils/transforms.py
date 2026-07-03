import torch
import torch.nn.functional as F


class DifferentiableEvalTransform(torch.nn.Module):
    def __init__(
        self,
        resize_size=256,
        crop_size=224,
        mean=(0.485, 0.456, 0.406),
        std=(0.229, 0.224, 0.225),
    ):
        super().__init__()
        self.resize_size = resize_size
        self.crop_size = crop_size

        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x):
        # x: (B, C, H, W) in [0,1], float32

        B, C, H, W = x.shape

        # --- Resize (short side = resize_size) ---
        if H < W:
            new_h = self.resize_size
            new_w = int(W * self.resize_size / H)
        else:
            new_w = self.resize_size
            new_h = int(H * self.resize_size / W)

        x = F.interpolate(x, size=(new_h, new_w), mode="bilinear", align_corners=False)

        # --- Center crop ---
        top = (new_h - self.crop_size) // 2
        left = (new_w - self.crop_size) // 2

        x = x[:, :, top : top + self.crop_size, left : left + self.crop_size]

        # --- Normalize ---
        x = (x - self.mean) / self.std

        return x


class DifferentiableSiglipTransform(torch.nn.Module):
    def __init__(
        self,
        size=384,  # important: matches your checkpoint
        mean=(0.5, 0.5, 0.5),
        std=(0.5, 0.5, 0.5),
    ):
        super().__init__()

        self.size = size
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x):
        # x: (B, C, H, W), float32 in [0,1]

        # --- Resize ---
        x = torch.nn.functional.interpolate(
            x,
            size=(self.size, self.size),
            mode="bicubic",
            align_corners=False,
        )

        # --- Normalize ---
        x = (x - self.mean) / self.std

        return x
    

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple, Union, Optional


class DifferentiableOpenCLIPTransform(nn.Module):
    def __init__(
        self,
        image_size: Union[int, Tuple[int, int]],
        mean=(0.48145466, 0.4578275, 0.40821073),
        std=(0.26862954, 0.26130258, 0.27577711),
        resize_mode: str = "shortest",   # "shortest" or "squash"
        interpolation: str = "bicubic",
        center_crop: bool = True,
    ):
        super().__init__()

        if isinstance(image_size, int):
            image_size = (image_size, image_size)

        self.image_size = image_size
        self.resize_mode = resize_mode
        self.interpolation = interpolation
        self.center_crop = center_crop

        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def _interp_mode(self):
        if self.interpolation == "bilinear":
            return "bilinear"
        elif self.interpolation == "bicubic":
            return "bicubic"
        else:
            raise ValueError(f"Unsupported interpolation: {self.interpolation}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B,3,H,W), assumed float in [0,1]
        if x.ndim != 4:
            raise ValueError(f"Expected 4D tensor (B,C,H,W), got {x.shape}")

        target_h, target_w = self.image_size
        _, _, H, W = x.shape

        mode = self._interp_mode()

        if self.resize_mode == "squash":
            x = F.interpolate(
                x,
                size=(target_h, target_w),
                mode=mode,
                align_corners=False if mode in ("bilinear", "bicubic") else None,
            )

        elif self.resize_mode == "shortest":
            scale = max(target_h / H, target_w / W)
            new_h = int(round(H * scale))
            new_w = int(round(W * scale))

            x = F.interpolate(
                x,
                size=(new_h, new_w),
                mode=mode,
                align_corners=False if mode in ("bilinear", "bicubic") else None,
            )

            if self.center_crop:
                top = max((new_h - target_h) // 2, 0)
                left = max((new_w - target_w) // 2, 0)
                x = x[:, :, top:top + target_h, left:left + target_w]

        else:
            raise ValueError(f"Unsupported resize_mode: {self.resize_mode}")

        x = (x - self.mean) / self.std
        return x
