"""Does a fine-tuned network learn the clinic instead of the lesion? -> results/clinic/<network>.csv
4 classes (bcc, bkl, mel, nv) from 2 clinics (rosendahl, vidir_modern), 20 lesions per class for training, one image
each. one_clinic: two classes only get images from rosendahl, the other two only from vidir_modern (all 6 ways), the
validation images too. mixed: every class gets half of its images from each clinic. The clinic only picks the images,
the network never sees it. Test: all test images of the 4 classes and 2 clinics, same_clinic = from the clinic that the
class has in one_clinic, other_clinic = from the other one. Both as balanced accuracy, guessing gives 0.25.
    python src/clinic.py resnet18      or      python src/clinic.py panderm"""
import copy
import itertools
from pathlib import Path
import sys
import time

import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader

from ham10000_fewshot.data import HAM10000, build_transforms
from ham10000_fewshot.metrics import compute_metrics
from ham10000_fewshot.models import build_model
from ham10000_fewshot.panderm import panderm
from ham10000_fewshot.splits import load_splits
from ham10000_fewshot.train import DEVICE, evaluate

CLASSES = ["bcc", "bkl", "mel", "nv"]
WAYS = list(itertools.combinations(CLASSES, 2))  # the two classes from rosendahl, the other two are from vidir_modern
name = sys.argv[1]
out = Path("results/clinic")
out.mkdir(parents=True, exist_ok=True)
df = load_splits("data")
df = df[df["dx"].isin(CLASSES) & df["dataset"].isin(["rosendahl", "vidir_modern"])].copy()
df["label"] = df["dx"].map(CLASSES.index)
test = df[df["split"] == "test"].copy()
test_loader = DataLoader(HAM10000(test, build_transforms(False)), batch_size=64)


def same_clinic(frame, rosendahl):
    """Images from rosendahl of the classes in rosendahl, and images from vidir_modern of the other two classes."""
    return (frame["dataset"] == "rosendahl") == frame["dx"].isin(rosendahl)


def sample(split, n, rosendahl, seed):
    """n lesions per class, one random image each. rosendahl=None: half of them from each clinic."""
    pool = df[df["split"] == split].sample(frac=1, random_state=seed).drop_duplicates("lesion_id")
    if rosendahl is None:
        return pool.groupby(["dx", "dataset"]).head(n // 2)
    return pool[same_clinic(pool, rosendahl)].groupby("dx").head(n)


def build():
    """The pretrained network with a new head for the 4 classes, and the learning rate for all but the head."""
    if name == "resnet18":
        backbone = build_model("finetune")
        backbone.fc = nn.Identity()
        return nn.Sequential(backbone, nn.Linear(512, 4)), 1e-4  # as finetune in train.py
    backbone = panderm()
    backbone.set_grad_checkpointing()  # much less memory on the card, a bit slower
    return nn.Sequential(backbone, nn.Linear(1024, 4)), 1e-5  # the much larger ViT-L needs smaller steps


def finetune(train, val, seed):
    """Recipe of train.py: AdamW, cosine schedule, stops when validation macro-F1 has not improved for 15 epochs.
    Returns the predicted classes of the test images and the best epoch."""
    torch.manual_seed(seed)
    model, lr = build()
    model.to(DEVICE)
    opt = torch.optim.AdamW([{"params": model[0].parameters(), "lr": lr},
                             {"params": model[1].parameters(), "lr": 1e-3}], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 100)
    train_loader = DataLoader(HAM10000(train, build_transforms(True)), batch_size=32, shuffle=True)
    val_loader = DataLoader(HAM10000(val, build_transforms(False)), batch_size=32)
    best_f1, best_epoch = -1.0, 0
    for epoch in range(1, 101):
        model.train()
        for x, y in train_loader:
            loss = nn.functional.cross_entropy(model(x.to(DEVICE)), y.to(DEVICE))
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        f1 = evaluate(model, val_loader)["macro_f1"]
        if f1 > best_f1:
            best_f1, best_epoch, best_state = f1, epoch, copy.deepcopy(model.state_dict())
        elif epoch - best_epoch >= 15:
            break
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        return torch.cat([model(x.to(DEVICE)).argmax(1).cpu() for x, _ in test_loader]).numpy(), best_epoch


rows = []
predictions = test[["image_id"]].copy()  # every run adds a column with its predicted class per test image
for seed in range(5):
    for i, rosendahl in enumerate(WAYS):
        for setting in ("mixed", "one_clinic"):
            start = time.time()
            picked = rosendahl if setting == "one_clinic" else None
            train = sample("train", 20, picked, 10 * seed + i)  # other images for every seed and way
            val = sample("val", 10, picked, 10 * seed + i)
            test["pred"], best_epoch = finetune(train, val, seed)
            same = same_clinic(test, rosendahl)
            row = {"network": name, "setting": setting, "rosendahl": "+".join(rosendahl), "seed": seed,
                   "best_epoch": best_epoch,
                   "same_clinic": compute_metrics(test["label"][same], test["pred"][same])["balanced_acc"],
                   "other_clinic": compute_metrics(test["label"][~same], test["pred"][~same])["balanced_acc"],
                   "seconds": round(time.time() - start)}
            rows.append(row)
            predictions[f"{setting} {row['rosendahl']} seed {seed}"] = test["pred"]  # 0-3 = bcc, bkl, mel, nv
            pd.DataFrame(rows).to_csv(out / f"{name}.csv", index=False)  # both after every run
            predictions.to_csv(out / f"{name}_predictions.csv", index=False)
            print(f"{len(rows)} of 60: {name} {setting} rosendahl={row['rosendahl']} seed {seed}: same clinic "
                  f"{row['same_clinic']:.2f}, other clinic {row['other_clinic']:.2f} ({row['seconds']} s)", flush=True)
print(pd.DataFrame(rows).groupby("setting")[["same_clinic", "other_clinic"]].mean().round(3))
