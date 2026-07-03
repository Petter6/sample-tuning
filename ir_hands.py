import torch

from handlandmarks.src.validate import get_acc
from torchvision.datasets import ImageFolder
from torch.utils.data import DataLoader, Dataset
from adapter.adapter import vladCNNHalfResidual, vladCNNHalf, PixelWiseCNNRes
from utils.energy import log_loss
from classifiers import CLIPClassifier
from utils.datasets import load_prompts
import numpy as np
from utils.viz import viz_adaptation
import torchvision
from torchvision import transforms

# toegestane afstand tot de echtwaarde
threshold = 0.01
epochs = 100
hands_src = "/home/petter/Documents/phd/dinodingen/clip_diff/handlandmarks/resources/rectangle-ir"
device = "cuda" if torch.cuda.is_available() else "cpu"

transform = torchvision.transforms.Compose(
    [
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        # transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
    ]
)


# eval de handen (call naar handen framework)
def evaluate(adapter, threshold):
    acc = get_acc(threshold, adapter)
    return acc


# train de adapter
def train(ds_loader, fm1, fm2, epochs, adapter, optim, scheduler, viz=False):
    for epoch in range(epochs):
        if epoch % 10 == 0:
            acc = evaluate(adapter, 0.05)
        print(acc)
        for images, labels in ds_loader:
            images = images.to(device)
            labels = labels.to(device)

            adapted_images = adapter(images)

            if viz:
                will = np.random.randint(0, len(images))
                viz_adaptation(images[will], adapted_images[will], epoch)

            fm1_score = log_loss(adapted_images, labels, fm1)
            fm2_score = log_loss(adapted_images, labels, fm2)

            loss = 0.5 * fm1_score.mean() + 0.5 * fm2_score.mean()

            optim.zero_grad()
            loss.backward()
            optim.step()
        scheduler.step()


# importeer de handen
hands_ds = ImageFolder(root=hands_src, transform=transform)
hands_loader = DataLoader(hands_ds, 22, True)

# importeer de adapter
adapter = vladCNNHalfResidual().to(device)
optim = torch.optim.Adam(adapter.parameters(), lr=1e-4)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=epochs)

# importeer de prompts
prompts = load_prompts("handen")

# importeer foundation models
fm1 = CLIPClassifier(prompts, arch="ViT-B-32", ds="laion400m_e32", device=device)
fm2 = CLIPClassifier(prompts, arch="ViT-B-32", ds="metaclip_fullcc", device=device)

# bevries de foundation models
for p in fm1.clip_model.parameters():
    p.requires_grad = False

for p in fm2.clip_model.parameters():
    p.requires_grad = False

train(hands_loader, fm1, fm2, epochs, adapter, optim, scheduler, viz=True)
