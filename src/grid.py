from pathlib import Path
import time

import numpy as np
import pandas as pd
import torch
from matplotlib.figure import Figure
from PIL import Image, ImageFilter

from ham10000_fewshot.data import get_loaders
from ham10000_fewshot.train import evaluate, train


def shades_of_gray(img, p=6):
    """Colour constancy: divide each channel by its p-norm, so the device's colour cast goes away."""
    x = np.asarray(img, dtype=float)
    light = (x ** p).mean((0, 1)) ** (1 / p)
    return Image.fromarray((x * light.mean() / light).clip(0, 255).astype(np.uint8))


# scenario 2 (Farbe oder Textur?): each operation on train, val and test; "none" is scenario 1
OPS = {"none": None,
       "gray": lambda img: img.convert("L").convert("RGB"),          # colour gone
       "blur": lambda img: img.filter(ImageFilter.GaussianBlur(2)),  # fine texture gone (sigma 2 px)
       "sog": shades_of_gray}                                        # device colour cast gone
REGIMES = ("frozen", "finetune", "scratch")
out = Path("results/scenario2")
(out / "models").mkdir(parents=True, exist_ok=True)
tests = {op: get_loaders("data", k=5, seed=0, extra_transform=f)[2] for op, f in OPS.items()}  # same for every k, seed

rows = pd.read_csv(out / "runs.csv").to_dict("records") if (out / "runs.csv").exists() else []  # resume
for op, f in OPS.items():
    for seed in (0, 1, 2):
        for k in (5, 10, 20):
            for regime in REGIMES:
                path = out / "models" / f"{op}_{regime}_k{k}_seed{seed}.pt"
                if path.exists():  # done before the restart
                    continue
                start = time.time()
                model, best_epoch, val_f1 = train(regime, k, seed, extra_transform=f)
                seconds = round(time.time() - start)
                for test_op in (OPS if op == "none" else [op]):  # scenario-1 models also on processed test images
                    m = evaluate(model, tests[test_op])  # test set once per run, with the best validation weights
                    m["confusion_matrix"] = m["confusion_matrix"].tolist()
                    rows.append({"op": op, "test_op": test_op, "regime": regime, "k": k, "seed": seed,
                                 "best_epoch": best_epoch, "val_macro_f1": val_f1, "seconds": seconds, **m})
                pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)  # after every run, so nothing is lost
                torch.save(model.state_dict(), path)  # last, so a saved model means its rows are in runs.csv

table = pd.DataFrame(rows).groupby(["op", "test_op", "regime", "k"])[["macro_f1", "balanced_acc", "best_epoch", "seconds"]]
table = table.agg(["mean", "std"]).round(3)  # std = sample standard deviation over the seeds
table.to_csv(out / "table.csv")
print(table)

fig = Figure(figsize=(12, 3.5), layout="tight")
for ax, op in zip(fig.subplots(1, len(OPS), sharey=True), OPS):
    for regime, color, marker in zip(REGIMES, ("#2a78d6", "#eb6834", "#1baf7a"), "os^"):
        f1 = table.loc[(op, op, regime), "macro_f1"]
        ax.errorbar(f1.index, f1["mean"], yerr=f1["std"], label=regime, color=color, marker=marker, capsize=3)
    ax.set(title=op, xlabel="labelled lesions per class (k)", xticks=(5, 10, 20))
fig.axes[0].set_ylabel("test macro-F1 (mean ± SD over seeds)")
fig.axes[0].legend()
fig.savefig(out / "macro_f1.png", dpi=200)
