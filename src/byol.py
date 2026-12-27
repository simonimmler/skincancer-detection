"""Experiment 2: train the ImageNet ResNet-18 further without labels (BYOL, Grill et al. 2020) -> results/methods/byol.pt
Only images of the training pool, no val or test image. Two random views of an image should get the same features."""
import copy
import math
from pathlib import Path
import time

import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torchvision import transforms as T
from torchvision.models import resnet18

from ham10000_fewshot.data import IMAGENET_MEAN, IMAGENET_STD
from ham10000_fewshot.splits import load_splits
from ham10000_fewshot.train import DEVICE

EPOCHS, BATCH = 100, 128
MEAN, STD = (torch.tensor(v, device=DEVICE).view(3, 1, 1) for v in (IMAGENET_MEAN, IMAGENET_STD))


def view(x):
    """Per image: crop of 30-100 % of the area, flips and 90 degree turns, brightness, contrast, saturation.
    No hue shift and no greyscale as in the original, because colour is part of the diagnosis."""
    def rand(low, high, *shape):
        return torch.empty(len(x), *shape, device=DEVICE).uniform_(low, high)
    side = rand(0.3, 1, 1).sqrt()
    zoom = torch.diag_embed(side * rand(-1, 1, 2).sign())  # negative = flipped
    zoom = torch.where(rand(0, 1, 1, 1) < 0.5, zoom.flip(2), zoom)  # axes swapped = turned by 90 degrees
    shift = (1 - side) * rand(-1, 1, 2)  # the crop stays inside the image
    grid = F.affine_grid(torch.cat([zoom, shift[:, :, None]], 2), [len(x), 3, 224, 224], align_corners=False)
    x = F.grid_sample(x, grid, align_corners=False) * rand(0.6, 1.4, 1, 1, 1)
    x = torch.lerp(x.mean((1, 2, 3), keepdim=True), x, rand(0.6, 1.4, 1, 1, 1))
    x = torch.lerp(x.mean(1, keepdim=True), x, rand(0.8, 1.2, 1, 1, 1))
    return (x.clamp(0, 1) - MEAN) / STD


def mlp(inputs):
    return nn.Sequential(nn.Linear(inputs, 1024), nn.BatchNorm1d(1024), nn.ReLU(), nn.Linear(1024, 256))


torch.manual_seed(0)
df = load_splits("data")
load = T.Compose([T.Resize(256), T.CenterCrop(256), T.PILToTensor()])
images = torch.stack([load(Image.open(p).convert("RGB")) for p in df[df["split"] == "train"]["path"]])
print(f"{len(images)} images of the training pool loaded", flush=True)

backbone = resnet18(weights="IMAGENET1K_V1")
backbone.fc = nn.Identity()
online = nn.Sequential(backbone, mlp(512)).to(DEVICE)
target = copy.deepcopy(online).requires_grad_(False)  # slow moving average of online
predictor = mlp(256).to(DEVICE)
opt = torch.optim.AdamW([{"params": backbone.parameters(), "lr": 1e-4},
                         {"params": [*online[1].parameters(), *predictor.parameters()], "lr": 1e-3}], weight_decay=1e-4)
steps, step = EPOCHS * (len(images) // BATCH), 0
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
for epoch in range(1, EPOCHS + 1):
    start = time.time()
    for idx in torch.randperm(len(images)).split(BATCH)[:len(images) // BATCH]:
        x = images[idx].to(DEVICE) / 255
        a, b = view(x), view(x)
        za, zb = target(a), target(b)
        opt.zero_grad()
        loss = 0
        for v, z in ((a, zb), (b, za)):  # one view after the other, needs only half the memory
            part = 1 - F.cosine_similarity(predictor(online(v)), z).mean()
            part.backward()
            loss += part.item()
        opt.step()
        sched.step()
        step += 1
        keep = 1 - 0.01 * (math.cos(math.pi * step / steps) + 1) / 2  # 0.99 rising to 1
        with torch.no_grad():
            for t, o in zip(target.parameters(), online.parameters()):
                t.lerp_(o, 1 - keep)
    spread = F.normalize(za).std(0).mean() * 16  # about 1 = features differ between images, 0 = collapsed
    print(f"BYOL epoch {epoch}/{EPOCHS}: loss {loss:.3f}, spread {spread:.2f}, {time.time() - start:.0f} s", flush=True)
out = Path("results/methods")
out.mkdir(parents=True, exist_ok=True)
torch.save(backbone.state_dict(), out / "byol.tmp")
(out / "byol.tmp").replace(out / "byol.pt")
