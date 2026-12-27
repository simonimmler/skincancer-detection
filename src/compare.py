"""Table and figure over all methods in results/methods/. Each method is compared with the ImageNet ResNet-18 trained
the same way (gain); the gains are paired, because the same seed means the same training images."""
from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure

STYLE = {"baseline": ("ImageNet ResNet-18", "#2a78d6", "o"), "byol": ("+ BYOL without labels", "#eb6834", "s"),
         "crop": ("cropped to the lesion", "#1baf7a", "^"), "resnet18": ("ImageNet ResNet-18", "#2a78d6", "o"),
         "dinov2": ("DINOv2 ViT-L/14", "#ee7fac", "D"), "panderm": ("PanDerm ViT-L/16", "#008a17", "v")}  # three per panel
out = Path("results/methods")
runs = pd.concat([pd.read_csv(f) for f in sorted(out.glob("*runs.csv"))], ignore_index=True)
control = runs[runs["method"].isin(["baseline", "resnet18"])][["regime", "k", "seed", "macro_f1"]]
runs = runs.merge(control.rename(columns={"macro_f1": "control"}), on=["regime", "k", "seed"], how="left")
runs["gain"] = runs["macro_f1"] - runs["control"]

groups = runs.groupby(["regime", "k", "method"])
table = groups[["val_macro_f1", "macro_f1", "balanced_acc", "gain"]].agg(["mean", "std"])
table["gain", "ci95"] = 2.26 * groups["gain"].sem()  # half width of the 95 % interval, t with 9 degrees of freedom
table["runs", ""] = groups.size()
table = table.round(3)
table.to_csv(out / "table.csv")
print(table.to_string())

fig = Figure(figsize=(12, 3.8), layout="tight")
regimes = [r for r in ("frozen", "finetune", "logreg") if r in table.index]
for ax, regime in zip(fig.subplots(1, len(regimes), sharey=True, squeeze=False)[0], regimes):
    for i, (method, (label, color, marker)) in enumerate(STYLE.items()):
        if (regime, 5, method) in table.index:
            f1 = table.xs((regime, method), level=("regime", "method"))["macro_f1"]
            ax.errorbar(f1.index + 0.3 * (i % 3 - 1), f1["mean"], yerr=f1["std"], label=label, color=color, marker=marker, capsize=3)
    ax.set(title=regime, xlabel="labelled lesions per class (k)", xticks=(5, 10, 20))
    ax.legend()
fig.axes[0].set_ylabel("test macro-F1 (mean ± SD over seeds)")
fig.savefig(out / "macro_f1.png", dpi=200)
