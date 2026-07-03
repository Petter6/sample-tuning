# contrast experiment: gamma sweep over all OpenCLIP models
from torch.utils.data import DataLoader, Subset
from torchvision.datasets import ImageFolder
import torch
import matplotlib.pyplot as plt
import numpy as np
import open_clip
import csv
from utils.energy import uncond_clip_energy, log_loss
from utils.datasets import load_prompts
from classifiers import OpenClipNotDiff
from clip_diff.clip_benching.degradations import (
    contrast_up,
    contrast_down,
    gaussian_blur,
    gaussian_noise,
    jpeg,
    shadows,
    accents,
    sharpness,
    structure,
    saturation_up,
    saturation_down,
    hue_up,
    hue_down,
    vignette,
    tint_blue,
    tint_green,
    tint_red,
)
from torchvision import transforms
import pandas as pd


device = "cuda" if torch.cuda.is_available() else "cpu"
torch.manual_seed(44)
torch.set_grad_enabled(False)

base_transform = transforms.Compose(
    [
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
    ]
)

import time

csv_path = f"results_{time.time():3f}.csv"
fieldnames = [
    "model",
    "pre_trained",
    "transformation",
    "intensity",
    "loss_type",
    "loss",
]

with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=fieldnames)
    writer.writeheader()

dataset_name = "imagenet"
dataset_path = "./data/imagenet/train"

prompts = load_prompts(dataset_name)
dataset = ImageFolder(dataset_path, transform=base_transform)
indices = torch.randperm(len(dataset))[:500]
dataset = Subset(dataset, indices)

deg_loader = DataLoader(
    dataset,
    batch_size=16,
    shuffle=False,
)

loss_type = "energy"  # "energy" or "log"
include_siglip = True  # optional baseline
intensities = np.linspace(0, 1, 40)
image_transforms = [
    contrast_up,
    contrast_down,
    gaussian_blur,
    gaussian_noise,
    jpeg,
    shadows,
    accents,
    sharpness,
    structure,
    saturation_up,
    saturation_down,
    hue_up,
    hue_down,
    vignette,
    tint_blue,
    tint_green,
    tint_red,
]

# [TO DO] put the path to results.csv
df = pd.read_csv(
    "/home/petter/Documents/phd/dinodingen/clip_diff/clip_benching/results.csv"
)

# Build a set of existing (model, pre_trained) pairs
existing_pairs = set(zip(df["model"], df["pre_trained"]))

# OpenCLIP exposes available pretrained pairs via list_pretrained()
# returns list of tuples: (model_name, pretrained_tag)
openclip_pairs = open_clip.list_pretrained()

# optional: filter out gigantic models if you want
openclip_pairs = [
    (m, p)
    for (m, p) in openclip_pairs
    if "bigG" not in m and "g-14" not in m.lower() and (m, p) not in existing_pairs
]

print(f"Found {len(openclip_pairs)} OpenCLIP model/checkpoint pairs.")

# build model configs
model_configs = []

for model_name, pretrained in openclip_pairs:
    run_name = f"openclip::{model_name}::{pretrained}"
    model_configs.append(
        {
            "name": run_name,
            "type": "openclip",
            "model_name": model_name,
            "pretrained": pretrained,
        }
    )

load_failures = []

# -----------------------------
# main loop over models
# -----------------------------
for cfg in model_configs:
    print("=" * 80)
    print(f"Running model: {cfg['name']}")

    # -------------------------
    # load model
    # -------------------------
    try:
        if cfg["type"] == "openclip":
            with torch.no_grad():
                selected_model = OpenClipNotDiff(
                    prompts=prompts,
                    model_name=cfg["model_name"],
                    pretrained=cfg["pretrained"],
                    device=device,
                )
        else:
            raise ValueError(f"Unknown model type: {cfg['type']}")

    except Exception as e:
        print(f"[SKIP] Failed to load {cfg['name']}: {e}")
        load_failures.append((cfg["name"], str(e)))
        continue

    import time

    # transformatie-bezem
    for trans in image_transforms:
        for intens in intensities:
            loss_total = 0.0
            count = 0
            batch = 0

            for images, labels in deg_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)

                # image transform
                adapted_images = trans(images, intens)

                try:
                    with torch.no_grad():
                        if loss_type == "energy":
                            score = uncond_clip_energy(
                                adapted_images, selected_model, -0.5
                            )
                        elif loss_type == "log":
                            score = log_loss(adapted_images, labels, selected_model)
                        else:
                            raise ValueError(f"Unknown loss_type: {loss_type}")

                    loss_total += score.mean().item()
                    count += 1

                except RuntimeError as e:
                    print(
                        f"[WARN] Runtime error for {cfg['name']} at trans={trans.__name__}: {e}"
                    )
                    break

                batch += 1

                del adapted_images, images, labels, score

            # schrijft naar de csv
            loss_dict = {
                "model": cfg["model_name"],
                "pre_trained": cfg["pretrained"],
                "transformation": trans.__name__,
                "intensity": intens,
                "loss_type": loss_type,
                "loss": loss_total / count,
            }

            with open(csv_path, "a", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writerow(loss_dict)

    # free model memory before next model
    del selected_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # -----------------------------
