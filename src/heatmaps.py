"""Where do the fine-tuned ResNet-18 and PanDerm look? A patch in the mean colour of the image covers one part after the
other, the map shows how far the log-odds of the true class fall -> results/heatmaps/
k = 20, mean over the models of seeds 0-2, 15 random test images per class."""
from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import torch
from matplotlib.figure import Figure
from PIL import Image
from sklearn.preprocessing import normalize
from torchvision import transforms as T

from ham10000_fewshot.data import IMAGENET_MEAN, IMAGENET_STD, build_transforms
from ham10000_fewshot.models import build_model
from ham10000_fewshot.panderm import fit_logreg, panderm
from ham10000_fewshot.splits import CLASSES, get_frames, load_splits
from ham10000_fewshot.train import DEVICE

PATCH, STEP = 48, 16
SEEDS = (0, 1, 2)
out = Path("results/heatmaps")
out.mkdir(parents=True, exist_ok=True)
df = load_splits("data")
df["row"] = range(len(df))  # position of the image in the feature table
X = normalize(np.load("results/methods/features_panderm.npy"))
nets, fits = [], []
for seed in SEEDS:
    train, val, test = get_frames(df, 20, seed)
    fits.append(fit_logreg(X[train["row"]], train["label"], X[val["row"]], val["label"]))
    nets.append(build_model("finetune"))
    nets[-1].load_state_dict(torch.load(f"results/scenario2/models/none_finetune_k20_seed{seed}.pt", map_location="cpu"))
    nets[-1].to(DEVICE).eval()
backbone = panderm().to(DEVICE).eval()


def resnet_logits(x):
    return np.stack([net(x).cpu().numpy() for net in nets])


def panderm_logits(x):
    features = normalize(backbone(x).cpu().numpy())
    return np.stack([fit.decision_function(features) for fit in fits])


def log_odds(z, c):  # log(p / (1 - p)) of class c
    return z[..., c] - np.logaddexp.reduce(np.delete(z, c, -1), -1)


masks = zipfile.ZipFile("data/HAM10000_segmentations_lesion_tschandl.zip")
names = {Path(n).name[:12]: n for n in masks.namelist() if n.endswith("_segmentation.png") and "MACOSX" not in n}
to_view = T.Compose([T.Resize(256), T.CenterCrop(224)])
corners = [(top, left) for top in range(0, 225 - PATCH, STEP) for left in range(0, 225 - PATCH, STEP)]
cover = np.zeros((len(corners), 224, 224), bool)
for i, (top, left) in enumerate(corners):
    cover[i, top:top + PATCH, left:left + PATCH] = True

rows, maps = [], {}
for image in test.groupby("label").sample(15, random_state=0).itertuples():
    x = build_transforms(False)(Image.open(image.path).convert("RGB"))
    x = torch.where(torch.from_numpy(cover)[:, None], x.mean((1, 2), keepdim=True), x)
    x = torch.cat([build_transforms(False)(Image.open(image.path).convert("RGB"))[None], x])  # first the uncovered image
    lesion = np.array(to_view(Image.open(masks.open(names[image.image_id])).convert("L"))) > 127
    for name, logits in {"ResNet-18": resnet_logits, "PanDerm": panderm_logits}.items():
        with torch.no_grad():
            z = np.concatenate([logits(b.to(DEVICE)) for b in x.split(32)], 1)  # (seed, position, class)
        drop = log_odds(z[:, :1], image.label) - log_odds(z[:, 1:], image.label)
        heat = np.tensordot(drop.mean(0), cover, 1) / cover.sum(0)  # per pixel the mean over all patches that cover it
        maps[image.image_id, name] = heat = heat.clip(0)
        predicted = z.argmax(-1)
        rows.append({"image_id": image.image_id, "label": image.label, "model": name,
                     "correct": (predicted[:, 0] == image.label).mean(), "flipped": (predicted[:, 1:] != predicted[:, :1]).mean(),
                     "largest_drop": drop.mean(0).max(), "inside_lesion": heat[lesion].sum() / heat.sum() if heat.any() else np.nan, "lesion_area": lesion.mean()})
runs = pd.DataFrame(rows)
runs.to_csv(out / "runs.csv", index=False)
print(runs.groupby("model")[["correct", "flipped", "largest_drop", "inside_lesion", "lesion_area"]].mean().round(3))

# per class the first image that all models get right, otherwise the one that most of them get right
best = runs.groupby(["label", "image_id"], sort=False)["correct"].mean().reset_index()
best = best.loc[best.groupby("label")["correct"].idxmax()]
paths = df.set_index("image_id")["path"]
right = runs.set_index(["image_id", "model"])["correct"]
fig = Figure(figsize=(14, 6.6), layout="constrained")
for column, image in zip(fig.subplots(3, len(CLASSES)).T, best.itertuples()):
    photo = to_view(Image.open(paths[image.image_id]).convert("RGB"))
    lesion = np.array(to_view(Image.open(masks.open(names[image.image_id])).convert("L"))) > 127
    column[0].imshow(photo)
    column[0].set_title(CLASSES[image.label])
    for ax, name in zip(column[1:], ("ResNet-18", "PanDerm")):
        heat = maps[image.image_id, name].clip(max=2) / 2  # same scale for all maps
        ax.imshow(photo.convert("L"), cmap="gray", vmin=0, vmax=255)
        im = ax.imshow(2 * heat, cmap="Reds", vmin=0, vmax=2, alpha=0.3 * (heat > 0.05) + 0.55 * heat)
        ax.set_xlabel(f"{right[image.image_id, name] * len(SEEDS):.0f} of {len(SEEDS)} models right")
    for ax, label in zip(column, ("image", "ResNet-18 finetune", "PanDerm")):
        ax.contour(lesion, levels=[0.5], colors="#2a78d6", linewidths=1)
        ax.set(xticks=[], yticks=[], ylabel=label if image.label == 0 else "")
fig.colorbar(im, ax=fig.axes, shrink=0.6, label="fall of the log-odds when covered", extend="max")
fig.savefig(out / "heatmaps.png", dpi=200)
