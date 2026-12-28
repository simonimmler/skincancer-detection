"""The whole grid "changed in training x changed in testing" for none, gray, blur and sog -> results/robustness/
scratch, frozen, finetune = the 108 ResNet-18 of scenario 2, no new training. resnet18 and panderm = logistic regression
on frozen features, fitted once per change, on the same training images (seeds 0-2)."""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from matplotlib.figure import Figure
from PIL import Image, ImageFilter
from sklearn.preprocessing import normalize
from torch import nn

from ham10000_fewshot.data import HAM10000, build_transforms
from ham10000_fewshot.metrics import compute_metrics
from ham10000_fewshot.models import build_model
from ham10000_fewshot.panderm import fit_logreg, panderm
from ham10000_fewshot.splits import get_frames, load_splits
from ham10000_fewshot.train import DEVICE


def shades_of_gray(img, p=6):
    x = np.asarray(img, dtype=float)
    light = (x ** p).mean((0, 1)) ** (1 / p)
    return Image.fromarray((x * light.mean() / light).clip(0, 255).astype(np.uint8))


OPS = {"none": None, "gray": lambda img: img.convert("L").convert("RGB"),  # the same four as in grid.py
       "blur": lambda img: img.filter(ImageFilter.GaussianBlur(2)), "sog": shades_of_gray}
MODELS = {"scratch": "ResNet-18 scratch", "frozen": "ResNet-18 frozen", "finetune": "ResNet-18 finetune",
          "resnet18": "ResNet-18 + log. regression", "panderm": "PanDerm + log. regression"}
RUNS = [(k, seed) for k in (5, 10, 20) for seed in (0, 1, 2)]
out = Path("results/robustness")
out.mkdir(parents=True, exist_ok=True)

df = load_splits("data")
frames = {run: get_frames(df, *run) for run in RUNS}  # train, val, test
test = frames[5, 0][2]
images = pd.concat([test] + [f for fs in frames.values() for f in fs[:2]]).drop_duplicates("image_id")  # test comes first
row_of = {image: i for i, image in enumerate(images["image_id"])}
backbones = {"resnet18": build_model("frozen"), "panderm": panderm()}
backbones["resnet18"].fc = nn.Identity()


@torch.no_grad()
def outputs(model, x):
    model = model.to(DEVICE).eval()
    return torch.cat([model(b.to(DEVICE)).cpu() for b in x.split(64)]).numpy()


rows, X = [], {}


def add(model, op, test_op, k, seed, y_pred):
    m = compute_metrics(test["label"], y_pred)
    m["confusion_matrix"] = m["confusion_matrix"].tolist()
    rows.append({"model": model, "op": op, "test_op": test_op, "k": k, "seed": seed, **m})


for test_op, f in OPS.items():
    x = torch.stack([x for x, _ in HAM10000(images, build_transforms(False), f)])
    for name, model in backbones.items():
        X[name, test_op] = normalize(outputs(model, x))
    for op in OPS:
        for regime in ("scratch", "frozen", "finetune"):
            for k, seed in RUNS:
                model = build_model(regime)
                model.load_state_dict(torch.load(f"results/scenario2/models/{op}_{regime}_k{k}_seed{seed}.pt", map_location="cpu"))
                add(regime, op, test_op, k, seed, outputs(model, x[:len(test)]).argmax(1))
    print(test_op, "done", flush=True)

for name in backbones:
    for op in OPS:
        for k, seed in RUNS:
            train, val = ([row_of[i] for i in f["image_id"]] for f in frames[k, seed][:2])
            y = images["label"].to_numpy()
            fit = fit_logreg(X[name, op][train], y[train], X[name, op][val], y[val])
            for test_op in OPS:
                add(name, op, test_op, k, seed, fit.predict(X[name, test_op][:len(test)]))

runs = pd.DataFrame(rows)
runs.to_csv(out / "runs.csv", index=False)
runs.groupby(["model", "k", "op", "test_op"])[["macro_f1", "balanced_acc"]].agg(["mean", "std"]).round(3).to_csv(out / "table.csv")

fig = Figure(figsize=(16, 3.6), layout="constrained")
for ax, (name, title) in zip(fig.subplots(1, len(MODELS), sharey=True), MODELS.items()):
    grid = runs[runs["model"] == name].groupby(["op", "test_op"])["macro_f1"].mean().unstack().loc[list(OPS), list(OPS)]
    im = ax.imshow(grid, cmap="Blues", vmin=0.1, vmax=0.42)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{grid.iloc[i, j]:.2f}", ha="center", va="center", color="white" if grid.iloc[i, j] > 0.3 else "black")
    ax.set(title=title, xlabel="test images", xticks=range(4), xticklabels=OPS, yticks=range(4), yticklabels=OPS)
fig.axes[0].set_ylabel("training images")
fig.colorbar(im, ax=fig.axes, label="test macro-F1\n(mean over k and 3 seeds)")
fig.savefig(out / "grid.png", dpi=200)
