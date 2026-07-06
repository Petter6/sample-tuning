from torch.utils.data import DataLoader, random_split
from torchvision import transforms as T
import torch
from utils.energy import log_loss, uncond_clip_energy
from torch.utils.data import Subset
from utils.datasets import load_prompts
from adapter.adapter import PixelWiseCNNRes
import numpy as np
from utils.datasets import ImagenetC
from utils.viz import viz_adaptation
from classifiers import CLIPClassifier
from torchvision.models import resnet50, ResNet50_Weights, vit_b_16, ViT_B_16_Weights
import csv

torch.manual_seed(42)


def log_result(file, model_name, dis_name, version, acc):
    with open(file, "a+", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([model_name, dis_name, version, acc])


def evaluate(model, ds, adapter=None, viz=False, epoch=None):
    if adapter:
        adapter.eval()

    model.eval()

    val_loader = DataLoader(ds, shuffle=False)
    goed = 0.0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)
            
            if adapter:
                adapted = adapter(images)
                if viz:
                    will = np.random.randint(0, len(images))
                    viz_adaptation(images[will], adapted[will], epoch)
                images = adapted

            preds = model(images).argmax(dim=1)

            goed += (preds == labels).sum().item()

    acc = float(goed) / len(val_loader.dataset)

    return acc


def make_aug_batch(
    image: torch.Tensor, aug_transform: T.Compose, n: int = 50
) -> torch.Tensor:
    """Repeat a single image (C, H, W) into a batch of n independently augmented copies."""
    return torch.stack([aug_transform(image) for _ in range(n)])


def train(
    fm1,
    fm2,
    downstream_model,
    adapter,
    dataloader,
    optim,
    epochs,
    scheduler,
    val_ds,
    dis_name,
    aug_transform,
    viz=False,
):
    best_acc = -1

    for epoch in range(epochs):
        for images, labels in dataloader:
            image = images[0].to(device)  # single image (C, H, W)
            aug_batch = make_aug_batch(image, aug_transform).to(device)  # (n, C, H, W)
            labels = labels.repeat(aug_batch.shape[0]).to(device)

            adapted_images = adapter(aug_batch)

            fm1_score = uncond_clip_energy(adapted_images, fm1, -1.0)
            fm2_score = uncond_clip_energy(adapted_images, fm2, -1.0)

            loss = 0.5 * fm1_score.mean() + 0.5 * fm2_score.mean()

            optim.zero_grad()
            loss.backward()
            optim.step()
        scheduler.step()
        train_acc = evaluate(downstream_model, val_ds, adapter, viz=viz, epoch=epoch)
        print(f"Epoch {epoch}/{epochs}; Validation accuracy: {train_acc}")

        if train_acc > best_acc:
            best_acc = train_acc
            torch.save(adapter.state_dict(), f"ckpts/{dis_name}.pth")


if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # the downstream model expects a normalised vector
    # if we leave this out the adapter would have to learn the normalisation first
    base_transform = T.Compose(
        [
            T.Resize(256),
            T.CenterCrop(224),
            T.ToTensor(),
            T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    aug_transform = T.Compose(
        [
            T.RandomHorizontalFlip(),
            T.RandomVerticalFlip(p=0.2),
            T.RandomRotation(degrees=30),
            T.RandomResizedCrop(224, scale=(0.6, 1.0)),
            # T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.1),
            # T.GaussianBlur(kernel_size=5, sigma=(0.1, 2.0)),
            # T.RandomGrayscale(p=0.1),
            # T.RandomAdjustSharpness(sharpness_factor=2, p=0.3),
            T.RandomErasing(p=0.3, scale=(0.02, 0.2)),
        ]
    )

    prompts = load_prompts("imagenet")

    # we use small models, as they have a stronger inductive prior
    fm1 = CLIPClassifier(prompts, arch="ViT-B-32", ds="laion400m_e32", device=device)
    fm2 = CLIPClassifier(prompts, arch="ViT-B-32", ds="metaclip_fullcc", device=device)

    downstream_name = "resnet50"

    if downstream_name == "resnet50":
        downstream_model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1).to(
            device=device
        )
    elif downstream_name == "vit-b":
        downstream_model = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1).to(
            device=device
        )

    epochs = 100
    severity = 1

    for p in fm1.clip_model.parameters():
        p.requires_grad = False

    for p in fm2.clip_model.parameters():
        p.requires_grad = False

    distortions = [
        "gaussian_noise",
        "shot_noise",
        "impulse_noise",
        "snow",
        "frost",
        "fog",
        "brightness",
        "contrast",
        "elastic_transform",
        "pixelate",
        "jpeg_compression",
        "speckle_noise",
        "gaussian_blur",
        "spatter",
        "saturate",
    ]

    for dis_name in distortions:
        print(dis_name)

        # we use a CNN with a very small receptive field, so it can't learn the task
        # (figure out the semantic meaning of the picture), because this will lead to
        # shortcut learning
        adapter = PixelWiseCNNRes().to(device)
        optim = torch.optim.Adam(adapter.parameters(), lr=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epochs)

        ds = ImagenetC(
            "./data/imagenet-c", dis_name, severity, transform=base_transform
        )
        # batch size = 1, because we are in an online setting
        ds = Subset(ds, np.random.choice(len(ds), 1, replace=False))
        train_ds, val_ds, test_ds = ds, ds, ds

        # what is the base acc. without adaptation?
        baseline_acc = evaluate(downstream_model, test_ds, None)
        log_result(
            "online_labelled.csv", downstream_name, dis_name, "baseline", baseline_acc
        )

        dataloader = DataLoader(train_ds, batch_size=1, shuffle=False, num_workers=4)

        train(
            fm1,
            fm2,
            downstream_model,
            adapter,
            dataloader,
            optim,
            epochs,
            scheduler,
            val_ds,
            dis_name,
            aug_transform=aug_transform,
            viz=True,
        )

        # what is the final acc. with adaptation?
        adapter.load_state_dict(torch.load(f"ckpts/{dis_name}.pth"))
        adapted_acc = evaluate(downstream_model, test_ds, adapter)
        log_result(
            "offline_labelled.csv", downstream_name, dis_name, "adapted", adapted_acc
        )
