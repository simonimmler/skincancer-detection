"""Dataset, transforms and DataLoaders. This is the interface Person B builds on:

    from ham10000_fewshot.data import get_loaders
    train_loader, val_loader, test_loader = get_loaders(root, k=10, seed=0)

and, for evaluation (see metrics.py):

    from ham10000_fewshot.metrics import compute_metrics
    m = compute_metrics(y_true, logits.argmax(1))   # dict: macro_f1, balanced_acc, recall_<class>, ...
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Optional

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

from .splits import CLASSES, get_frames, load_splits

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class RandomRotate90:
    """Rotate a (C,H,W) tensor by a random multiple of 90 degrees (square input)."""

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return torch.rot90(x, int(torch.randint(0, 4, (1,))), dims=(1, 2))


def build_transforms(train: bool, image_size: int = 224) -> T.Compose:
    """Train: resize (short side 256) -> random 224 crop -> flips -> rot90 -> ImageNet normalisation.
    Eval: resize (short side 256) -> centre 224 crop -> normalisation. Same for all regimes."""
    resize = int(round(image_size * 256 / 224))
    if train:
        steps = [T.Resize(resize), T.RandomCrop(image_size),
                 T.RandomHorizontalFlip(), T.RandomVerticalFlip(),
                 T.ToTensor(), RandomRotate90()]
    else:
        steps = [T.Resize(resize), T.CenterCrop(image_size), T.ToTensor()]
    return T.Compose(steps + [T.Normalize(IMAGENET_MEAN, IMAGENET_STD)])


class HAM10000(Dataset):
    """Returns (image tensor, label index). ``extra_transform`` is an optional PIL->PIL
    operation applied first, to all splits alike (hook for preprocessing experiments)."""

    def __init__(self, frame, transform: Callable, extra_transform: Optional[Callable] = None):
        self.paths = frame["path"].tolist()
        self.labels = frame["label"].astype(int).tolist()
        self.transform, self.extra = transform, extra_transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, i: int):
        img = Image.open(self.paths[i]).convert("RGB")
        if self.extra is not None:
            img = self.extra(img)
        return self.transform(img), self.labels[i]


def get_loaders(root: str | Path, k: int, seed: int, batch_size: int = 32, num_workers: int = 0,
                image_size: int = 224, extra_transform: Optional[Callable] = None):
    """(train_loader, val_loader, test_loader) for k lesions per class and a seed.

    train: 7*k images, shuffled, augmented, shuffling seeded by ``seed``.
    val:   fixed, <= 20 lesions per class, no augmentation.
    test:  whole test partition (natural class distribution), no augmentation.
    num_workers=0 is the safe default on macOS/MPS; pin_memory is off (not supported on MPS).
    """
    df = load_splits(root)
    tr, va, te = get_frames(df, k, seed)
    g = torch.Generator().manual_seed(seed)
    kw = dict(batch_size=batch_size, num_workers=num_workers, pin_memory=False)
    train = DataLoader(HAM10000(tr, build_transforms(True, image_size), extra_transform),
                       shuffle=True, generator=g, drop_last=False, **kw)
    val = DataLoader(HAM10000(va, build_transforms(False, image_size), extra_transform), shuffle=False, **kw)
    test = DataLoader(HAM10000(te, build_transforms(False, image_size), extra_transform), shuffle=False, **kw)
    return train, val, test
